// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPointCloudNeighborhoods,
  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_INVALID_QUERY,
  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatDensity,
  GPUSplatToVoxelGrid,
  GPU_SPLAT_DENSITY_FLAGS,
  GPU_SPLAT_DENSITY_PARAMETER_LENGTH,
  getGPUSplatDensityParameterValues,
  getGPUSplatToVoxelGridParameterValues,
  type GPUSplatDensityPort,
  type GPUSplatNeighborsPort,
  type GPUSplatDensitySettings
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import seeded from './gpu-splat-density-fixture.json';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type DensityScene = {
  positions: Float32Array;
  scales: Float32Array;
  rotations: Float32Array;
  opacities: Float32Array;
  mask: Uint32Array;
};
type DensityLists = {
  counts: Uint32Array;
  indices: Uint32Array;
  squaredDistances: Float32Array;
  capacity: number;
};
type Vector = [number, number, number];

const MISSING_ROW = 0xffffffff;
const VOLUME_FACTOR = (4 * Math.PI) / 3;
const FIELD_TOLERANCE = 3e-6;
const DISTANCE_TOLERANCE = 2e-6;
const DENSITY_RELATIVE_TOLERANCE = 5e-6;

function makeSceneViews(fixture: Fixture, scene: DensityScene) {
  const positions = fixture.view('float32x3', scene.positions, 8);
  const scales = fixture.view('float32x3', scene.scales);
  const mask = fixture.view('uint32', scene.mask);
  const rotations = fixture.view('float32', scene.rotations, 16);
  return {
    scene: {
      positions: positions.view,
      scales: scales.view,
      rotations: fixture.graph.createDataView(rotations.view.buffer, {
        format: 'float32x4',
        length: scene.opacities.length,
        byteOffset: 16
      }),
      opacities: fixture.view('float32', scene.opacities).view,
      mask: mask.view
    },
    positions,
    scales,
    mask
  };
}

function makeNeighborViews(fixture: Fixture, lists: DensityLists) {
  const counts = fixture.view('uint32', lists.counts);
  const indices = fixture.view('uint32', lists.indices);
  const squaredDistances = fixture.view('float32', lists.squaredDistances);
  return {
    counts,
    indices,
    squaredDistances,
    port: {
      capacity: lists.capacity,
      counts: counts.view,
      indices: indices.view,
      squaredDistances: squaredDistances.view
    }
  };
}

function makeOutputViews(fixture: Fixture, rowCount: number) {
  const fieldDensities = fixture.view('float32', new Float32Array(rowCount).fill(NaN), 4);
  const neighborDensities = fixture.view('float32', new Float32Array(rowCount).fill(NaN));
  const eligibleNeighborDensities = fixture.view('float32', new Float32Array(rowCount).fill(NaN));
  const supportCounts = fixture.view('uint32', new Uint32Array(rowCount).fill(MISSING_ROW));
  const kthDistances = fixture.view('float32', new Float32Array(rowCount).fill(NaN));
  const kthDensities = fixture.view('float32', new Float32Array(rowCount).fill(NaN));
  const rowStatus = fixture.view('uint32', new Uint32Array(rowCount).fill(MISSING_ROW));
  const candidateOverflow = fixture.view('uint32', new Uint32Array([MISSING_ROW]));
  const invalidCount = fixture.view('uint32', new Uint32Array([MISSING_ROW]));
  return {
    eligibleNeighborDensities,
    port: {
      fieldDensities: fieldDensities.view,
      neighborDensities: neighborDensities.view,
      eligibleNeighborDensities: eligibleNeighborDensities.view,
      supportCounts: supportCounts.view,
      kthDistances: kthDistances.view,
      kthDensities: kthDensities.view,
      rowStatus: rowStatus.view,
      status: {candidateOverflow: candidateOverflow.view, invalidCount: invalidCount.view}
    },
    async read() {
      return {
        fieldDensities: await readFloats(fieldDensities.buffer, 4),
        neighborDensities: await readFloats(neighborDensities.buffer),
        supportCounts: await readIntegers(supportCounts.buffer),
        kthDistances: await readFloats(kthDistances.buffer),
        kthDensities: await readFloats(kthDensities.buffer),
        rowStatus: await readIntegers(rowStatus.buffer),
        candidateOverflow: (await readIntegers(candidateOverflow.buffer))[0],
        invalidCount: (await readIntegers(invalidCount.buffer))[0]
      };
    }
  };
}

type DensityResults = Awaited<ReturnType<ReturnType<typeof makeOutputViews>['read']>>;

function expectFloat(actual: number, expected: number, tolerance: number, label: string) {
  const message = `${label}: got ${actual}, expected ${expected}, tolerance ${tolerance}`;
  expect(Number.isFinite(actual), message).toBe(true);
  expect(Math.abs(actual - expected), message).toBeLessThanOrEqual(tolerance);
}

function getFieldTolerance(value: number, maximumTerms: number): number {
  // Positive terms cannot cancel. Allow 8e-6 relative for float32 projection and exp
  // on these fixtures, plus the bound gamma_n on n rounded float32 additions.
  const accumulatedRoundoff = maximumTerms * 2 ** -24;
  return Math.abs(value) * (8e-6 + accumulatedRoundoff / (1 - accumulatedRoundoff));
}

function expectResults(
  actual: DensityResults,
  expected: DensityResults,
  label: string,
  maximumTerms: number
) {
  for (const field of [
    'supportCounts',
    'rowStatus',
    'candidateOverflow',
    'invalidCount'
  ] as const) {
    expect(actual[field], `${label} ${field}`).toEqual(expected[field]);
  }
  for (const field of [
    'fieldDensities',
    'kthDistances',
    'neighborDensities',
    'kthDensities'
  ] as const) {
    expect(actual[field].length, `${label} ${field} length`).toBe(expected[field].length);
    for (const [row, value] of expected[field].entries()) {
      const tolerance =
        value === 0
          ? 0
          : field === 'fieldDensities'
            ? Math.min(FIELD_TOLERANCE, getFieldTolerance(value, maximumTerms))
            : field === 'kthDistances'
              ? DISTANCE_TOLERANCE
              : Math.abs(value) * DENSITY_RELATIVE_TOLERANCE;
      expectFloat(actual[field][row], value, tolerance, `${label} ${field} row ${row}`);
    }
  }
}

function getTriplet(values: Float32Array, row: number): Vector {
  const offset = 3 * row;
  return [values[offset], values[offset + 1], values[offset + 2]];
}

function subtract(first: Vector, second: Vector): Vector {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function cross(first: Vector, second: Vector): Vector {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

/** Brute-force float64 lists with deterministic distance/row ordering. */
function computeLists(scene: DensityScene, radius: number, capacity: number): DensityLists {
  const rowCount = scene.opacities.length;
  const lists = {
    capacity,
    counts: new Uint32Array(rowCount),
    indices: new Uint32Array(rowCount * capacity).fill(MISSING_ROW),
    squaredDistances: new Float32Array(rowCount * capacity).fill(Infinity)
  };
  for (let row = 0; row < rowCount; row++) {
    const position = getTriplet(scene.positions, row);
    const neighbors = Array.from({length: rowCount}, (_, neighbor) => {
      const displacement = subtract(position, getTriplet(scene.positions, neighbor));
      const squaredDistance = displacement.reduce((sum, component) => sum + component ** 2, 0);
      return {neighbor, squaredDistance};
    })
      .filter(entry => entry.neighbor !== row && entry.squaredDistance <= radius ** 2)
      .sort(
        (first, second) =>
          first.squaredDistance - second.squaredDistance || first.neighbor - second.neighbor
      );
    lists.counts[row] = neighbors.length;
    for (const [slot, entry] of neighbors.slice(0, capacity).entries()) {
      lists.indices[row * capacity + slot] = entry.neighbor;
      lists.squaredDistances[row * capacity + slot] = entry.squaredDistance;
    }
  }
  return lists;
}

/** Float64 Gaussian via inverse quaternion action on a vector, independent of WGSL matrices. */
function computeFieldTerm(scene: DensityScene, center: Vector, neighbor: number): number {
  const offset = subtract(center, getTriplet(scene.positions, neighbor));
  const [scalar, first, second, third] = scene.rotations.subarray(4 * neighbor, 4 * neighbor + 4);
  const length = Math.hypot(scalar, first, second, third);
  const inverseVector: Vector = [-first / length, -second / length, -third / length];
  const firstCross = cross(inverseVector, offset);
  const secondCross = cross(inverseVector, firstCross);
  const scale = getTriplet(scene.scales, neighbor);
  const squaredNorm = offset.reduce((sum, component, axis) => {
    const local = component + 2 * ((scalar / length) * firstCross[axis] + secondCross[axis]);
    return sum + (local / scale[axis]) ** 2;
  }, 0);
  return scene.opacities[neighbor] * Math.exp(-0.5 * squaredNorm);
}

function computeDensity(
  scene: DensityScene,
  lists: DensityLists,
  settings: GPUSplatDensitySettings
) {
  const flags = GPU_SPLAT_DENSITY_FLAGS;
  const {radius, neighborCount = 1, includeSelf = false, minimumAlpha = 1 / 255} = settings;
  const rowCount = scene.opacities.length;
  const invalid = Array.from({length: rowCount}, (_, row) => {
    const rotation = scene.rotations.subarray(4 * row, 4 * row + 4);
    const opacity = scene.opacities[row];
    return (
      !getTriplet(scene.positions, row).every(Number.isFinite) ||
      !getTriplet(scene.scales, row).every(scale => Number.isFinite(scale) && scale > 0) ||
      !rotation.every(Number.isFinite) ||
      Math.hypot(...rotation) === 0 ||
      !Number.isFinite(opacity) ||
      opacity < 0 ||
      opacity > 1
    );
  });
  const results: DensityResults = {
    fieldDensities: [],
    neighborDensities: [],
    supportCounts: [],
    kthDistances: [],
    kthDensities: [],
    rowStatus: [],
    candidateOverflow: 0,
    invalidCount: 0
  };
  for (let row = 0; row < rowCount; row++) {
    const count = lists.counts[row];
    const truncated = count > lists.capacity;
    let rowFlags = truncated ? flags.TRUNCATED : 0;
    if (truncated) results.candidateOverflow = 1;
    let field = 0;
    let neighborDensity = 0;
    let support = 0;
    let kthDistance = 0;
    let kthDensity = 0;
    if (scene.mask[row] === 0) {
      rowFlags |= flags.MASKED;
    } else if (invalid[row]) {
      rowFlags |= flags.INVALID;
      results.invalidCount++;
    }
    if (scene.mask[row] !== 0 && !invalid[row]) {
      neighborDensity = count / (VOLUME_FACTOR * radius ** 3);
      const center = getTriplet(scene.positions, row);
      const usableDistances = [];
      const start = row * lists.capacity;
      const end = start + Math.min(count, lists.capacity);
      for (let slot = start; slot < end; slot++) {
        const neighbor = lists.indices[slot];
        if (
          neighbor === row ||
          neighbor >= rowCount ||
          invalid[neighbor] ||
          scene.mask[neighbor] === 0
        ) {
          continue;
        }
        const term = computeFieldTerm(scene, center, neighbor);
        field += term;
        if (term >= minimumAlpha) support++;
        const squaredDistance = lists.squaredDistances[slot];
        if (Number.isFinite(squaredDistance) && squaredDistance >= 0) {
          usableDistances.push(Math.sqrt(squaredDistance));
        }
      }
      if (includeSelf) field += scene.opacities[row];
      if (usableDistances.length < neighborCount) {
        rowFlags |= flags.KTH_MISSING;
      } else {
        kthDistance = usableDistances[neighborCount - 1];
        if (kthDistance === 0) rowFlags |= flags.KTH_ZERO_DISTANCE;
        else kthDensity = neighborCount / (VOLUME_FACTOR * kthDistance ** 3);
      }
    }
    results.fieldDensities.push(field);
    results.neighborDensities.push(neighborDensity);
    results.supportCounts.push(support);
    results.kthDistances.push(kthDistance);
    results.kthDensities.push(kthDensity);
    results.rowStatus.push(rowFlags);
  }
  return results;
}

function makeIsotropicScene(
  positions: readonly number[],
  scale: number,
  opacity: number
): DensityScene {
  const rowCount = positions.length / 3;
  return {
    positions: new Float32Array(positions),
    scales: new Float32Array(rowCount * 3).fill(scale),
    rotations: new Float32Array(Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat()),
    opacities: new Float32Array(rowCount).fill(opacity),
    mask: new Uint32Array(rowCount).fill(1)
  };
}

it('evaluates isotropic and anisotropic closed forms and clears stale outputs on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeIsotropicScene(
    [
      3, 0, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 3, 0, 0, 6.25, 0, 0, 6.5, 0, 0, 20, 0, 0, 22, 0, 0, 40, 0,
      0, 40, 0, 0
    ],
    2,
    0.75
  );
  scene.scales.set([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 3, 1, 1, -1, 2, 2]);
  scene.rotations[8] = 2;
  scene.opacities[2] = 1;
  scene.mask[4] = 0;
  const capacity = 3;
  const initial = {radius: 4, neighborCount: 1, minimumAlpha: 0.1};
  const parameters = new GPUParameterBuffer(device, {
    id: 'density-replay-parameters',
    format: 'float32',
    length: GPU_SPLAT_DENSITY_PARAMETER_LENGTH,
    values: getGPUSplatDensityParameterValues(initial, capacity)
  });
  try {
    const ordered = [
      [3, 4, 2],
      [2],
      [0, 1, 3],
      [0, 4, 2],
      [0, 3, 2],
      [6, 0, 3],
      [5, 0, 3],
      [8],
      [7],
      [10],
      [9]
    ];
    const distances = [
      [0, 0, 9],
      [9],
      [9, 9, 9],
      [0, 0, 9],
      [0, 0, 9],
      [0.0625, 10.5625, 10.5625],
      [0.0625, 12.25, 12.25],
      [4],
      [4],
      [0],
      [0]
    ];
    const lists = {
      capacity,
      counts: new Uint32Array([5, 1, 4, 5, 5, 4, 4, 1, 1, 1, 1]),
      indices: new Uint32Array(
        ordered.flatMap(row => [...row, ...Array(capacity - row.length).fill(MISSING_ROW)])
      ),
      squaredDistances: new Float32Array(
        distances.flatMap(row => [...row, ...Array(capacity - row.length).fill(Infinity)])
      )
    };
    const sceneViews = makeSceneViews(fixture, scene);
    const neighborViews = makeNeighborViews(fixture, lists);
    const output = makeOutputViews(fixture, scene.opacities.length);
    fixture.graph.add(
      new GPUSplatDensity({
        scene: sceneViews.scene,
        neighbors: neighborViews.port,
        parameters: parameters.importToGraph(fixture.graph),
        output: output.port
      })
    );
    await fixture.run();
    const first = await output.read();
    expectResults(
      first,
      computeDensity(scene, lists, initial),
      'handwritten initial frame',
      capacity
    );
    // Using the query's covariance would give exp(-18) on both axes. Using the neighbor's
    // anisotropic (3, 1, 1) scales gives exp(-1/2) along x and exp(-9/2) along y.
    expectFloat(first.fieldDensities[0], Math.exp(-0.5), FIELD_TOLERANCE, 'anisotropic x');
    expectFloat(first.fieldDensities[1], Math.exp(-4.5), FIELD_TOLERANCE, 'anisotropic y');
    expectFloat(first.fieldDensities[7], 0.75 * Math.exp(-0.5), FIELD_TOLERANCE, 'isotropic pair');
    expectFloat(
      first.fieldDensities[8],
      0.75 * Math.exp(-0.5),
      FIELD_TOLERANCE,
      'reverse isotropic pair'
    );
    expect(first.supportCounts.slice(0, 2), 'only the x-axis term reaches 0.1').toEqual([1, 0]);
    expect(
      first.rowStatus[0],
      'true count exceeds the list while one usable neighbor is retained'
    ).toBe(GPU_SPLAT_DENSITY_FLAGS.TRUNCATED);
    expect(first.kthDistances[0], 'invalid and masked nearer neighbors are skipped').toBe(3);
    expect(first.rowStatus[9], 'coincident neighbor invalidates only the kth density').toBe(
      GPU_SPLAT_DENSITY_FLAGS.KTH_ZERO_DISTANCE
    );
    expect(first.candidateOverflow).toBe(1);
    expect(first.invalidCount).toBe(1);

    const replay = {radius: 2, neighborCount: 2, minimumAlpha: 1, includeSelf: true};
    scene.mask[0] = 0;
    scene.scales[9] = 2;
    const replayLists = computeLists(scene, replay.radius, capacity);
    sceneViews.mask.buffer.write(scene.mask);
    sceneViews.scales.buffer.write(scene.scales);
    neighborViews.indices.buffer.write(replayLists.indices);
    neighborViews.counts.buffer.write(replayLists.counts);
    neighborViews.squaredDistances.buffer.write(replayLists.squaredDistances);
    parameters.write(getGPUSplatDensityParameterValues(replay, capacity));
    await fixture.run();
    const second = await output.read();
    expectResults(
      second,
      computeDensity(scene, replayLists, replay),
      'handwritten replay frame',
      capacity + 1
    );
    expect(second.fieldDensities[0], 'new mask clears the previous field').toBe(0);
    expect(second.kthDistances[7], 'missing rank clears the previous distance').toBe(0);
    expect(second.rowStatus[9], 'missing rank replaces the coincident status').toBe(
      GPU_SPLAT_DENSITY_FLAGS.KTH_MISSING
    );
    expect(second.candidateOverflow, 'smaller radius clears prior truncation').toBe(0);
    expect(second.invalidCount, 'repair clears prior invalid count').toBe(0);

    // The public packer refuses this rank. Bypassing it still rewrites every result on the GPU.
    parameters.write(new Float32Array([2, capacity + 1, 1, 1]));
    await fixture.run();
    const invalid = await output.read();
    for (const [row, kept] of scene.mask.entries()) {
      expect(invalid.rowStatus[row], `invalid parameter row ${row}`).toBe(
        kept ? GPU_SPLAT_DENSITY_FLAGS.INVALID_PARAMETERS : GPU_SPLAT_DENSITY_FLAGS.MASKED
      );
      expect(
        [
          invalid.fieldDensities[row],
          invalid.neighborDensities[row],
          invalid.supportCounts[row],
          invalid.kthDistances[row],
          invalid.kthDensities[row]
        ],
        `invalid parameter row ${row} clears all values`
      ).toEqual([0, 0, 0, 0, 0]);
    }
    expect([invalid.candidateOverflow, invalid.invalidCount]).toEqual([0, 0]);
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

function addIndexedDensity(
  fixture: Fixture,
  scene: DensityScene,
  settings: GPUSplatDensitySettings,
  capacity: number,
  grid: NonNullable<ConstructorParameters<typeof GPUPointCloudNeighborhoods>[0]['grid']>
) {
  const rowCount = scene.opacities.length;
  const sceneViews = makeSceneViews(fixture, scene);
  const neighbors = makeNeighborViews(fixture, {
    capacity,
    counts: new Uint32Array(rowCount),
    indices: new Uint32Array(rowCount * capacity).fill(MISSING_ROW),
    squaredDistances: new Float32Array(rowCount * capacity).fill(NaN)
  });
  fixture.graph.add(
    new GPUPointCloudNeighborhoods({
      positions: sceneViews.scene.positions,
      radius: settings.radius,
      capacity,
      grid,
      output: neighbors.port
    })
  );
  const output = makeOutputViews(fixture, rowCount);
  fixture.graph.add(
    new GPUSplatDensity({
      scene: sceneViews.scene,
      neighbors: neighbors.port,
      output: output.port,
      ...settings
    })
  );
  return output;
}

it('uses the full indexed lattice count and the kth retained distance at the lattice center', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions: number[] = [];
    const spacing = 0.5;
    const radius = 4 * spacing;
    for (let depth = -4; depth <= 4; depth++) {
      for (let row = -4; row <= 4; row++) {
        for (let column = -4; column <= 4; column++)
          positions.push(column * spacing, row * spacing, depth * spacing);
      }
    }
    const scene = makeIsotropicScene(positions, spacing, 0.5);
    const capacity = 64;
    const output = addIndexedDensity(
      fixture,
      scene,
      {radius, neighborCount: 6, minimumAlpha: 0.1},
      capacity,
      {
        origin: [-2.5, -2.5, -2.5],
        dimensions: [11, 11, 11],
        cellSize: spacing
      }
    );
    await fixture.run();
    const actual = await output.read();
    const center = 364;
    const latticeCount = 256;
    const expectedDensity = latticeCount / (VOLUME_FACTOR * radius ** 3);
    expectFloat(
      actual.neighborDensities[center],
      expectedDensity,
      expectedDensity * DENSITY_RELATIVE_TOLERANCE,
      'full lattice count despite truncation'
    );
    // Four lattice spacings enclose 256 other lattice points. The continuous volume encloses
    // 268.08 unit cells; their difference is 4.51%, giving the 4.6% approximation tolerance.
    expectFloat(
      actual.neighborDensities[center],
      1 / spacing ** 3,
      0.046 / spacing ** 3,
      'asymptotic lattice density'
    );
    expectFloat(
      actual.kthDistances[center],
      spacing,
      DISTANCE_TOLERANCE,
      'six axis neighbors at h'
    );
    const expectedKthDensity = 6 / (VOLUME_FACTOR * spacing ** 3);
    expectFloat(
      actual.kthDensities[center],
      expectedKthDensity,
      expectedKthDensity * DENSITY_RELATIVE_TOLERANCE,
      'lattice kth density'
    );
    const lists = computeLists(scene, radius, capacity);
    expect(lists.counts[center], 'integer lattice count from the float64 enumeration').toBe(
      latticeCount
    );
    const expected = computeDensity(scene, lists, {radius, neighborCount: 6, minimumAlpha: 0.1});
    expectFloat(
      actual.fieldDensities[center],
      expected.fieldDensities[center],
      Math.min(2e-5, getFieldTolerance(expected.fieldDensities[center], capacity)),
      'truncated field sums exactly the nearest 64 terms within float32 tolerance'
    );
    expect(actual.supportCounts[center]).toBe(expected.supportCounts[center]);
    expect(actual.rowStatus[center]).toBe(GPU_SPLAT_DENSITY_FLAGS.TRUNCATED);
    const eligible = await readFloats(output.eligibleNeighborDensities.buffer);
    const retainedDensity = capacity / (VOLUME_FACTOR * radius ** 3);
    expectFloat(
      eligible[center],
      retainedDensity,
      retainedDensity * DENSITY_RELATIVE_TOLERANCE,
      'eligible density is a lower bound when geometric lists were truncated'
    );
    expect(actual.candidateOverflow).toBe(1);
    expect(actual.invalidCount).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('matches the float64 reference and independent SciPy fixture on a seeded indexed scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = {
      positions: new Float32Array(seeded.positions),
      scales: new Float32Array(seeded.scales),
      rotations: new Float32Array(seeded.rotations),
      opacities: new Float32Array(seeded.opacities),
      mask: new Uint32Array(seeded.mask)
    };
    const {radius, neighborCount, minimumAlpha, capacity} = seeded;
    const settings = {radius, neighborCount, minimumAlpha};
    const output = addIndexedDensity(fixture, scene, settings, capacity, {
      origin: [-2, -2, -2],
      dimensions: [8, 8, 8],
      cellSize: 0.5
    });
    await fixture.run();
    const actual = await output.read();
    const expected = computeDensity(scene, computeLists(scene, radius, capacity), settings);
    expectResults(
      expected,
      seeded.expected,
      'float64 reference versus independent SciPy fixture',
      capacity
    );
    expectResults(actual, expected, 'indexed seeded scene', capacity);
  } finally {
    fixture.destroy();
  }
});

it('retains a representable distance from a subnormal squared-distance word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const distance = 2 ** -74;
    const radius = 2 * distance;
    const scene = makeIsotropicScene([0, 0, 0, distance, 0, 0], distance, 0.75);
    const neighbors = makeNeighborViews(fixture, {
      capacity: 1,
      counts: new Uint32Array([1, 1]),
      indices: new Uint32Array([1, 0]),
      squaredDistances: new Float32Array([distance ** 2, distance ** 2])
    });
    const output = makeOutputViews(fixture, 2);
    fixture.graph.add(
      new GPUSplatDensity({
        scene: makeSceneViews(fixture, scene).scene,
        neighbors: neighbors.port,
        output: output.port,
        radius
      })
    );
    await fixture.run();
    const actual = await output.read();
    const maximumFloat32 = (2 - 2 ** -23) * 2 ** 127;
    expect(actual.kthDistances, 'sqrt of positive subnormal squared distances').toEqual([
      distance,
      distance
    ]);
    expect(actual.neighborDensities, 'overflowing radius densities saturate').toEqual([
      maximumFloat32,
      maximumFloat32
    ]);
    expect(actual.kthDensities, 'overflowing kth densities saturate').toEqual([
      maximumFloat32,
      maximumFloat32
    ]);
    expect(actual.rowStatus, 'no coincident-neighbor or invalid-parameter flags').toEqual([0, 0]);
    for (const [row, field] of actual.fieldDensities.entries()) {
      expectFloat(field, 0.75 * Math.exp(-0.5), FIELD_TOLERANCE, `tiny-scale field at row ${row}`);
    }
  } finally {
    fixture.destroy();
  }
});

function addListedDensity(
  fixture: Fixture,
  scene: DensityScene,
  lists: DensityLists,
  settings: GPUSplatDensitySettings
) {
  const sceneViews = makeSceneViews(fixture, scene);
  const neighbors = makeNeighborViews(fixture, lists);
  const output = makeOutputViews(fixture, scene.opacities.length);
  fixture.graph.add(
    new GPUSplatDensity({
      ...settings,
      scene: sceneViews.scene,
      neighbors: neighbors.port,
      output: output.port
    })
  );
  return {sceneViews, neighbors, output};
}

it('propagates incomplete coverage from indexed neighborhoods even without list truncation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0.875, 0.5, 0.5, 1.125, 0.5, 0.5], 1, 1);
    const {scene: sceneViews, positions} = makeSceneViews(fixture, scene);
    const lists = makeNeighborViews(fixture, computeLists(scene, 0.5, 1));
    const producerStatus = fixture.view('uint32', new Uint32Array([MISSING_ROW, MISSING_ROW]));
    const neighbors = {...lists.port, status: producerStatus.view} satisfies GPUSplatNeighborsPort;
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: sceneViews.positions,
        radius: 0.5,
        capacity: 1,
        grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]},
        supportBounds: {minimum: [0, 0, 0], maximum: [1, 1, 1]},
        output: neighbors
      })
    );
    const output = makeOutputViews(fixture, 2);
    fixture.graph.add(
      new GPUSplatDensity({
        scene: sceneViews,
        neighbors,
        radius: 0.5,
        output: {...output.port, kthDistances: undefined, kthDensities: undefined}
      })
    );
    await fixture.run();
    const producer = await readIntegers(producerStatus.buffer);
    expect(producer[0], 'in-grid query whose radius extends beyond support').toBe(
      GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED
    );
    expect(producer[1], 'out-of-grid producer query').toBe(
      GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_INVALID_QUERY |
        GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED
    );
    expect(await readIntegers(lists.counts.buffer), 'neither producer list was truncated').toEqual([
      0, 0
    ]);
    const incomplete = await output.read();
    expect(incomplete.fieldDensities, 'missing neighbor would contribute exp(-0.25²/2)').toEqual([
      0, 0
    ]);
    expect(incomplete.rowStatus).toEqual(
      new Array(2).fill(GPU_SPLAT_DENSITY_FLAGS.NEIGHBORHOOD_INCOMPLETE)
    );
    expect(incomplete.candidateOverflow).toBe(1);
    expect(incomplete.invalidCount, 'both Gaussian rows are valid').toBe(0);

    scene.positions.set([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    positions.buffer.write(scene.positions, 8);
    await fixture.run();
    const complete = await output.read();
    expect(complete.fieldDensities, 'coincident covered neighbors').toEqual([1, 1]);
    expect(complete.rowStatus, 'coverage status is cleared on replay').toEqual([0, 0]);
    expect(complete.candidateOverflow).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('preserves the thin-axis displacement when the rounded scene offsets coincide', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0.00121, 0.00001, 0, 300, 400, 0], 1, 1);
    scene.scales.set([500, 0.001, 1], 3);
    scene.rotations.set([2, 0, 0, 1], 4);
    const lists = computeLists(scene, 501, 1);
    const {sceneViews, neighbors, output} = addListedDensity(fixture, scene, lists, {
      radius: 501,
      minimumAlpha: 0.375
    });
    for (const [query, expectedCount] of [
      [[0.00121, 0.00001, 0], 1],
      [[0.001233, -0.00001, 0], 0]
    ] as const) {
      scene.positions.set(query);
      const x = scene.positions[0] - 300;
      const y = scene.positions[1] - 400;
      sceneViews.positions.buffer.write(scene.positions, 8);
      neighbors.squaredDistances.buffer.write(new Float32Array(2).fill(x * x + y * y));
      await fixture.run();
      const actual = await output.read();
      // Quaternion [2, 0, 0, 1] has exact principal axes (3/5, 4/5, 0), (-4/5, 3/5, 0).
      // Rounding the world-space difference first produces identical floats for these queries.
      expect([Math.fround(x), Math.fround(y)]).toEqual([-299.998779296875, -400]);
      const along = (3 * x + 4 * y) / 5;
      const across = (-4 * x + 3 * y) / 5;
      const expected = Math.exp(-0.5 * ((along / 500) ** 2 + (across / scene.scales[4]) ** 2));
      expectFloat(actual.fieldDensities[0], expected, 2e-6, `thin-axis field at ${query}`);
      expect(
        actual.supportCounts[0],
        `thin-axis support at ${query}, field ${actual.fieldDensities[0]}`
      ).toBe(expectedCount);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    mode: 'moving the grid',
    cellSize: 64,
    sourceScale: [500, 0.001, 1],
    minimumAlpha: 0.375,
    supportCounts: [1, 0],
    roundedXY: [299.998779296875, 400],
    frames: [
      {origin: [-31.998790740966797, -31.999990463256836, -32], centre: [300, 400, 0]},
      {origin: [-31.998767852783203, -32.0000114440918, -32], centre: [300, 400, 0]}
    ]
  },
  {
    mode: 'moving the Gaussian',
    cellSize: 128,
    sourceScale: [500, 0.001, 1],
    minimumAlpha: 0.375,
    supportCounts: [1, 0],
    roundedXY: [299.998779296875, 400],
    frames: [
      {origin: [236, 336, -64], centre: [0.00121, 0.00001, 0]},
      {origin: [236, 336, -64], centre: [0.001233, -0.00001, 0]}
    ]
  },
  {
    mode: 'moving only along z by less than one ulp of the displacement',
    cellSize: 128,
    sourceScale: [500, 0.001, 1],
    minimumAlpha: 0.36785,
    supportCounts: [1, 1],
    roundedXY: [300, 400],
    frames: [
      {origin: [236, 336, -63], centre: [0, 0, 0]},
      {origin: [236, 336, -63], centre: [0, 0, 2 ** -26]}
    ]
  },
  {
    mode: 'preserving a tiny normal offset after exact grid cancellation',
    cellSize: 1,
    sourceScale: [1, 1, 2 ** -105],
    minimumAlpha: 0.75,
    supportCounts: [0],
    roundedXY: [0.25, 0],
    frames: [{origin: [-0.5, -0.5, -0.5], centre: [0.25, 0, 2 ** -105]}]
  }
] as const)('matches density and voxel support for a thin Gaussian when $mode', async ({
  cellSize,
  frames,
  minimumAlpha,
  roundedXY,
  sourceScale,
  supportCounts
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 0, 0, 0, 0], 1, 1);
    scene.opacities[0] = 0;
    scene.scales.set(sourceScale, 3);
    scene.rotations.set([2, 0, 0, 1], 4);
    const sceneViews = makeSceneViews(fixture, scene);
    const radius = 501;
    const lists = makeNeighborViews(fixture, computeLists(scene, radius, 1));
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: sceneViews.scene.positions,
        radius,
        capacity: 1,
        output: lists.port
      })
    );
    const density = makeOutputViews(fixture, 2);
    fixture.graph.add(
      new GPUSplatDensity({
        scene: sceneViews.scene,
        neighbors: lists.port,
        radius,
        minimumAlpha,
        output: density.port
      })
    );
    const grid = {origin: frames[0].origin, cellSize, dimensions: [1, 1, 1] as const};
    const settings = {minimumAlpha, supportSigma: 3};
    const parameters = fixture.view(
      'float32',
      getGPUSplatToVoxelGridParameterValues(settings, grid)
    );
    const voxelDensity = fixture.view('float32', new Float32Array([NaN]));
    const voxelCount = fixture.view('uint32', new Uint32Array([MISSING_ROW]));
    const statusWord = () => fixture.view('uint32', new Uint32Array([MISSING_ROW])).view;
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        scene: sceneViews.scene,
        grid,
        maximumReachCells: 8,
        parameters: parameters.view,
        output: {
          density: voxelDensity.view,
          count: voxelCount.view,
          status: {
            invalidCount: statusWord(),
            candidateOverflow: statusWord(),
            approximation: statusWord(),
            unresolvedCount: statusWord()
          }
        }
      })
    );

    for (const [frameIndex, {origin, centre}] of frames.entries()) {
      const words = getGPUSplatToVoxelGridParameterValues(settings, {...grid, origin});
      const query = origin.map((_, axis) => words[axis] + words[3] / 2);
      scene.positions.set([...query, ...centre]);
      expect(Array.from(scene.positions.subarray(0, 3))).toEqual(query);
      const x = query[0] - scene.positions[3];
      const y = query[1] - scene.positions[4];
      const z = query[2] - scene.positions[5];
      expect([Math.abs(Math.fround(x)), Math.abs(Math.fround(y))]).toEqual(roundedXY);
      // The two principal axes are (3/5, 4/5, 0) and (-4/5, 3/5, 0).
      const along = (3 * x + 4 * y) / 5;
      const across = (-4 * x + 3 * y) / 5;
      const expected = Math.exp(
        -0.5 *
          ((along / scene.scales[3]) ** 2 +
            (across / scene.scales[4]) ** 2 +
            (z / scene.scales[5]) ** 2)
      );
      const expectedCount = supportCounts[frameIndex];
      expect(Number(expected >= minimumAlpha)).toBe(expectedCount);
      sceneViews.positions.buffer.write(scene.positions, 8);
      parameters.buffer.write(words);
      await fixture.run();
      const result = await density.read();
      // One nonzero term falls inside voxel support and is exact in the voxel fixed-point unit.
      const tolerance = getFieldTolerance(expected, 1);
      expectFloat(result.fieldDensities[0], expected, tolerance, `density frame ${frameIndex}`);
      expect(result.supportCounts[0], `density count frame ${frameIndex}`).toBe(expectedCount);
      const [field] = await readFloats(voxelDensity.buffer);
      const [count] = await readIntegers(voxelCount.buffer);
      expectFloat(field, expected, tolerance, `voxel field frame ${frameIndex}`);
      expect(count, `voxel count frame ${frameIndex}, field ${field}`).toBe(expectedCount);
    }
  } finally {
    fixture.destroy();
  }
});

it('counts opacity exactly at a positive threshold only for coincident centres', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 0, 0, 0, 0], 128, 0.5);
    const lists = computeLists(scene, 1, 1);
    const {sceneViews, neighbors, output} = addListedDensity(fixture, scene, lists, {
      radius: 1,
      minimumAlpha: 0.5
    });
    await fixture.run();
    const coincident = await output.read();
    expect(coincident.supportCounts, 'inclusive threshold at the shared centre').toEqual([1, 1]);

    scene.positions[3] = 1 / 64;
    sceneViews.positions.buffer.write(scene.positions, 8);
    neighbors.squaredDistances.buffer.write(new Float32Array([1 / 4096, 1 / 4096]));
    await fixture.run();
    const separated = await output.read();
    const term = 0.5 * Math.exp(-0.5 * (1 / (64 * 128)) ** 2);
    expect(
      separated.fieldDensities,
      `the positive displacement field ${term} rounds to 0.5`
    ).toEqual([0.5, 0.5]);
    expect(separated.supportCounts, 'the unrounded term is below threshold').toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('counts an invalid Gaussian only when it participates in the scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 0], 1, 1);
    scene.scales[0] = 0;
    scene.mask[0] = 0;
    const {sceneViews, output} = addListedDensity(fixture, scene, computeLists(scene, 1, 1), {
      radius: 1
    });
    await fixture.run();
    const masked = await output.read();
    expect(masked.invalidCount).toBe(0);
    expect(masked.rowStatus).toEqual([GPU_SPLAT_DENSITY_FLAGS.MASKED]);
    expect([
      ...masked.fieldDensities,
      ...masked.neighborDensities,
      ...masked.supportCounts,
      ...masked.kthDistances,
      ...masked.kthDensities,
      ...(await readFloats(output.eligibleNeighborDensities.buffer))
    ]).toEqual([0, 0, 0, 0, 0, 0]);

    scene.mask[0] = 1;
    sceneViews.mask.buffer.write(scene.mask);
    await fixture.run();
    const unmasked = await output.read();
    expect(unmasked.invalidCount).toBe(1);
    expect(unmasked.rowStatus).toEqual([GPU_SPLAT_DENSITY_FLAGS.INVALID]);

    scene.scales[0] = 1;
    sceneViews.scales.buffer.write(scene.scales);
    await fixture.run();
    const repaired = await output.read();
    expect(repaired.invalidCount).toBe(0);
    expect(repaired.rowStatus).toEqual([GPU_SPLAT_DENSITY_FLAGS.KTH_MISSING]);
  } finally {
    fixture.destroy();
  }
});

it('retains a normal Gaussian tail below the default support threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 0, 5, 0, 0], 1, 0.5);
    const {output} = addListedDensity(fixture, scene, computeLists(scene, 5, 1), {radius: 5});
    await fixture.run();
    const actual = await output.read();
    const term = 0.5 * Math.exp(-12.5);
    // A 3-sigma voxel support cutoff or a minimumAlpha cutoff would discard this term.
    for (const [row, field] of actual.fieldDensities.entries()) {
      expectFloat(field, term, getFieldTolerance(term, 1), `five-sigma tail at row ${row}`);
    }
    expect(actual.supportCounts).toEqual([0, 0]);
    expect(actual.rowStatus).toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('retains weak field terms and adds self opacity before rounding the field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const weakOpacity = 3 * 2 ** -26;
    const selfOpacity = 5 * 2 ** -26;
    const scene = makeIsotropicScene(new Array<number>(12).fill(0), 1, 1);
    scene.opacities.set([selfOpacity, 1, weakOpacity, weakOpacity]);
    const radius = 1;
    const capacity = 3;
    const neighbors = makeNeighborViews(fixture, computeLists(scene, radius, capacity));
    const output = makeOutputViews(fixture, scene.opacities.length);
    const parameters = fixture.view(
      'float32',
      getGPUSplatDensityParameterValues({radius}, capacity)
    );
    fixture.graph.add(
      new GPUSplatDensity({
        scene: makeSceneViews(fixture, scene).scene,
        neighbors: neighbors.port,
        parameters: parameters.view,
        output: output.port
      })
    );

    // Coincident neighbours contribute their exact opacities. Each weak term is below
    // half an ulp of 1, so the old serial float32 sum returns 1 for the order [1, 2, 3].
    const neighborField = 1 + 2 * weakOpacity;
    await fixture.run();
    const first = await output.read();
    expect(first.fieldDensities[0], `float64 neighbor field ${neighborField}`).toBe(
      Math.fround(neighborField)
    );

    // Adding self to the already rounded neighbour field would give 1 + 2 ulps.
    parameters.buffer.write(
      getGPUSplatDensityParameterValues({radius, includeSelf: true}, capacity)
    );
    await fixture.run();
    const second = await output.read();
    const fullField = neighborField + selfOpacity;
    expect(second.fieldDensities[0], `float64 field with self ${fullField}`).toBe(
      Math.fround(fullField)
    );
  } finally {
    fixture.destroy();
  }
});

it('distinguishes geometric from eligible radius density after applying the scene mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 0, 0.5, 0, 0], 1, 1);
    scene.mask[1] = 0;
    const output = addIndexedDensity(fixture, scene, {radius: 1}, 1, {
      origin: [-1, -1, -1],
      cellSize: 1,
      dimensions: [3, 3, 3]
    });
    await fixture.run();
    const result = await output.read();
    const geometricDensity = 1 / VOLUME_FACTOR;
    expectFloat(
      result.neighborDensities[0],
      geometricDensity,
      geometricDensity * DENSITY_RELATIVE_TOLERANCE,
      'the producer still reports one geometric neighbor'
    );
    expect(await readFloats(output.eligibleNeighborDensities.buffer)).toEqual([0, 0]);
    expect(result.fieldDensities).toEqual([0, 0]);
    expect(result.supportCounts).toEqual([0, 0]);
    expect(result.candidateOverflow).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('recovers kth distances when the point-cloud producer rounds the square to zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const separation = 2 ** -76;
    const scene = makeIsotropicScene([0, 0, 0, separation, 0, 0], 1, 1);
    const sceneViews = makeSceneViews(fixture, scene);
    const capacity = 1;
    const radius = 1;
    const lists = makeNeighborViews(fixture, {
      capacity,
      counts: new Uint32Array(2),
      indices: new Uint32Array(2).fill(MISSING_ROW),
      squaredDistances: new Float32Array(2).fill(NaN)
    });
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: sceneViews.scene.positions,
        radius,
        capacity,
        output: lists.port
      })
    );
    const output = makeOutputViews(fixture, 2);
    fixture.graph.add(
      new GPUSplatDensity({
        scene: sceneViews.scene,
        neighbors: lists.port,
        radius,
        output: output.port
      })
    );
    await fixture.run();
    expect(await readIntegers(lists.indices.buffer)).toEqual([1, 0]);
    expect(await readFloats(lists.squaredDistances.buffer)).toEqual([0, 0]);
    const recovered = await output.read();
    const maximumFloat32 = (2 - 2 ** -23) * 2 ** 127;
    expect(recovered.kthDistances).toEqual([separation, separation]);
    expect(recovered.kthDensities).toEqual([maximumFloat32, maximumFloat32]);
    expect(recovered.rowStatus).toEqual([0, 0]);

    scene.positions[3] = 2 ** -128;
    sceneViews.positions.buffer.write(scene.positions, 8);
    await fixture.run();
    const unresolved = await output.read();
    expect(unresolved.kthDistances).toEqual([0, 0]);
    expect(unresolved.kthDensities).toEqual([0, 0]);
    expect(unresolved.rowStatus).toEqual(
      new Array(2).fill(GPU_SPLAT_DENSITY_FLAGS.KTH_DISTANCE_UNRESOLVED)
    );

    scene.positions[3] = 0;
    sceneViews.positions.buffer.write(scene.positions, 8);
    await fixture.run();
    const coincident = await output.read();
    expect(coincident.kthDistances).toEqual([0, 0]);
    expect(coincident.kthDensities).toEqual([0, 0]);
    expect(coincident.rowStatus).toEqual(
      new Array(2).fill(GPU_SPLAT_DENSITY_FLAGS.KTH_ZERO_DISTANCE)
    );
  } finally {
    fixture.destroy();
  }
});

it('keeps the zero axes of both shared unequal-square rotations on thin splats', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 1, 0, 0, 0, 11, 0, 0, 10, 0, 0], 2, 1);
    scene.scales.set([2, 2, 2 ** -30], 3);
    scene.scales.set([2 ** -30, 2, 2], 9);
    scene.rotations.set([1, 5, 5, 7], 4);
    scene.rotations.set([1, 7, 5, 5], 12);
    const {output} = addListedDensity(fixture, scene, computeLists(scene, 1, 1), {radius: 1});
    await fixture.run();
    const result = await output.read();
    // Each displacement projects to 0 along the smallest scale and to 0.6/0.8
    // along the other two axes. A nonzero rounded diagonal can erase the field.
    const expected = Math.exp(-0.125);
    for (const row of [0, 2]) {
      expectFloat(
        result.fieldDensities[row],
        expected,
        getFieldTolerance(expected, 1),
        `row ${row}`
      );
      expect(result.supportCounts[row]).toBe(1);
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps a displaced Gaussian below its peak at the common density and voxel sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 0, 2 ** -14, 0, 0], 1, 0.5);
    scene.opacities[0] = 0;
    const output = addIndexedDensity(fixture, scene, {radius: 1, minimumAlpha: 0.5}, 1, {
      origin: [-1, -1, -1],
      cellSize: 1,
      dimensions: [3, 3, 3]
    });
    const voxelCount = fixture.view('uint32', new Uint32Array([MISSING_ROW]));
    const statusWord = () => fixture.view('uint32', new Uint32Array([MISSING_ROW])).view;
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        scene: makeSceneViews(fixture, scene).scene,
        grid: {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]},
        minimumAlpha: 0.5,
        output: {
          count: voxelCount.view,
          status: {
            invalidCount: statusWord(),
            candidateOverflow: statusWord(),
            approximation: statusWord(),
            unresolvedCount: statusWord()
          }
        }
      })
    );
    await fixture.run();
    const result = await output.read();
    expect(result.fieldDensities[0], 'the displaced field rounds to the source opacity').toBe(0.5);
    expect(result.supportCounts[0], 'its contribution is strictly below the threshold').toBe(0);
    expect(await readIntegers(voxelCount.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {opacity: 1, invalidWords: [1, 0, 0, 0]},
  {opacity: 0.5, invalidWords: [0, 1, 0, 0]}
])('publishes unusable surrounding-field evidence after an invalid parameter replay ($opacity)', async ({
  opacity,
  invalidWords
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeIsotropicScene([0, 0, 0, 0, 0, 0], 1, opacity);
    const sceneViews = makeSceneViews(fixture, scene);
    const lists = makeNeighborViews(fixture, computeLists(scene, 1, 1));
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: sceneViews.scene.positions,
        radius: 1,
        capacity: 1,
        output: lists.port
      })
    );
    const parameters = fixture.view(
      'float32',
      getGPUSplatDensityParameterValues({radius: 1, minimumAlpha: 0, includeSelf: false}, 1)
    );
    const output = makeOutputViews(fixture, 2);
    const density: GPUSplatDensityPort = output.port;
    fixture.graph.add(
      new GPUSplatDensity({
        scene: sceneViews.scene,
        neighbors: lists.port,
        parameters: parameters.view,
        output: {...output.port, ...density, kthDistances: undefined, kthDensities: undefined}
      })
    );
    await fixture.run();
    const usable = await output.read();
    expect(usable.fieldDensities).toEqual([opacity, opacity]);
    expect(usable.rowStatus).toEqual([0, 0]);

    parameters.buffer.write(new Float32Array(invalidWords));
    await fixture.run();
    const unavailable = await output.read();
    expect(unavailable.fieldDensities).toEqual([0, 0]);
    expect(unavailable.rowStatus).toEqual(
      new Array(2).fill(GPU_SPLAT_DENSITY_FLAGS.INVALID_PARAMETERS)
    );
    expect(unavailable.candidateOverflow).toBe(0);
  } finally {
    fixture.destroy();
  }
});
