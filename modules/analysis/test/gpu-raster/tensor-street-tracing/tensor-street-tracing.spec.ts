// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/gpu-network-cost-matrix';
import {GPUTensorFieldStreetTracing} from '../../../src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing';
import {
  getGPUTensorFieldStreetTracingParameterValues,
  getGPUTensorStreetBasisValues
} from '../../../src/gpu-network/tensor-street-tracing/street-tracing-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getStreetOutputs,
  withStreetFixtureSetup,
  type StreetFormat
} from './street-tracing-fixture';
import {
  computeStreetReference,
  GRID_SCENE,
  type Point,
  type ReferenceScene
} from './street-tracing-reference';

function createFixture(
  device: Device,
  scene: ReferenceScene,
  options: {
    maximumIterations?: number;
    positionCapacity?: number;
    pieceCapacity?: number;
    route?: boolean;
  } = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  return withStreetFixtureSetup(buffers, () => {
    const view = <Format extends StreetFormat>(name: string, format: Format, length: number) => {
      const components = format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
      const buffer = createOutputBuffer(device, length * components);
      buffers.set(name, buffer);
      return importGraphBuffer(graph, name, buffer, format, length);
    };
    const input = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      data: Float32Array | Uint32Array
    ) => {
      const buffer = createInputBuffer(device, data);
      buffers.set(name, buffer);
      return importGraphBuffer(graph, name, buffer, format, data.length);
    };
    const {grid, seed, seedRows, seedColumns, stepsPerDirection} = scene;
    const cellCount = grid.height * grid.width;
    const lineCapacity = 2 * seedRows * seedColumns;
    const output = getStreetOutputs(
      view,
      cellCount,
      lineCapacity,
      options.positionCapacity ?? lineCapacity * (2 * stepsPerDirection + 1),
      options.pieceCapacity
    );
    const contributor = new GPUTensorFieldStreetTracing({
      grid,
      seedRows,
      seedColumns,
      stepsPerDirection,
      intersectionCapacity: 128,
      maximumIterations: options.maximumIterations ?? 8,
      seed: input('seed', 'uint32', Uint32Array.of(seed)),
      snapTolerance: input('tolerance', 'float32', Float32Array.of(0)),
      parameters: input(
        'parameters',
        'float32',
        getGPUTensorFieldStreetTracingParameterValues(scene.settings, grid)
      ),
      basis:
        scene.elements && input('basis', 'float32', getGPUTensorStreetBasisValues(scene.elements)),
      elevation: scene.elevations && {
        id: 'elevation',
        format: 'float32',
        storage: {kind: 'buffer', values: input('height', 'float32', scene.elevations)},
        scale: scene.elevationScale,
        validity: scene.heightValidity && input('height-validity', 'uint32', scene.heightValidity)
      },
      waterMask: scene.water && {
        id: 'water',
        format: 'uint32',
        storage: {kind: 'buffer', values: input('water', 'uint32', scene.water)},
        validity: scene.waterValidity && input('water-validity', 'uint32', scene.waterValidity)
      },
      output
    });
    graph.add(contributor);
    if (options.route) {
      graph.add(
        new GPUNetworkCostMatrix({
          nodedTopology: contributor.outputTopology,
          startNodes: input('route-start', 'uint32', Uint32Array.of(0)),
          targetNodes: input('route-targets', 'uint32', Uint32Array.of(0, 1, 2, 3, 4, 5)),
          maximumIterations: 8,
          output: {
            costs: view('route-costs', 'float32', 6),
            status: {sourceComplete: view('source-complete', 'uint32', 1)}
          }
        })
      );
    }
    const compiled = graph.compile();
    return {
      encode() {
        submitGraph(device, compiled, undefined);
      },
      update(name: string, values: Float32Array | Uint32Array) {
        buffers.get(name)!.write(values);
      },
      integers(name: string, length?: number) {
        return readUint32(buffers.get(name)!, length);
      },
      floats(name: string, length?: number) {
        return readFloat32(buffers.get(name)!, length);
      },
      async status(names: string[]) {
        return Promise.all(names.map(async name => (await readUint32(buffers.get(name)!, 1))[0]));
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          for (const buffer of buffers.values()) buffer.destroy();
        }
      }
    };
  });
}
type StreetFixture = ReturnType<typeof createFixture>;

function compareFloats(actual: number[], expected: number[], tolerance = 0.00002) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value), `finite value at ${index}`).toBe(true);
    expect(Math.abs(value - expected[index]), `absolute error at ${index}`).toBeLessThanOrEqual(
      tolerance
    );
  }
}

async function compareLines(fixture: StreetFixture, scene: ReferenceScene) {
  const {streets} = computeStreetReference(scene);
  const [count, positionCount] = await fixture.status(['line-count', 'position-count']);
  expect(count).toBe(streets.length);
  const offsets = await fixture.integers('line-offsets');
  const expectedOffsets = [0];
  for (const street of streets)
    expectedOffsets.push(expectedOffsets.at(-1)! + street.points.length);
  expect(positionCount).toBe(expectedOffsets.at(-1));
  expect(offsets.slice(0, count + 1)).toEqual(expectedOffsets);
  expect(offsets.slice(count + 1).every(offset => offset === positionCount)).toBe(true);
  if (count) {
    expect(await fixture.integers('line-ids', count)).toEqual(streets.map(street => street.id));
    compareFloats(
      await fixture.floats('line-positions', 2 * positionCount),
      streets.flatMap(street => street.points.flatMap(point => [...point]))
    );
  }
  return streets;
}

async function compareField(fixture: StreetFixture, scene: ReferenceScene) {
  const {eigenvectors} = computeStreetReference(scene);
  const actual = await fixture.floats('eigenvectors');
  expect(actual).toHaveLength(4 * eigenvectors.length);
  for (const [cell, families] of eigenvectors.entries()) {
    for (const family of [0, 1]) {
      const direction = families?.[family];
      const horizontal = actual[4 * cell + 2 * family];
      const vertical = actual[4 * cell + 2 * family + 1];
      if (direction) {
        expect(Math.hypot(horizontal, vertical)).toBeCloseTo(1, 5);
        expect(Math.abs(horizontal * direction[0] + vertical * direction[1])).toBeCloseTo(1, 5);
      } else {
        expect(Number.isNaN(horizontal) && Number.isNaN(vertical)).toBe(true);
      }
    }
  }
}

async function readStreets(fixture: StreetFixture) {
  const [count, vertices] = await fixture.status(['line-count', 'position-count']);
  if (!count) return [];
  const [offsets, ids, positions] = await Promise.all([
    fixture.integers('line-offsets', count + 1),
    fixture.integers('line-ids', count),
    fixture.floats('line-positions', vertices * 2)
  ]);
  expect(positions.every(Number.isFinite)).toBe(true);
  return ids.map((id, index) => ({
    id,
    points: Array.from({length: offsets[index + 1] - offsets[index]}, (_, vertex): Point => {
      const slot = offsets[index] + vertex;
      return [positions[2 * slot], positions[2 * slot + 1]];
    })
  }));
}

const difference = (first: Point, second: Point): Point => [
  first[0] - second[0],
  first[1] - second[1]
];
const cross = (first: Point, second: Point) => first[0] * second[1] - first[1] * second[0];
const dot = (first: Point, second: Point) => first[0] * second[0] + first[1] * second[1];

function segmentDistance(first: Point, last: Point, otherFirst: Point, otherLast: Point) {
  const direction = difference(last, first);
  const otherDirection = difference(otherLast, otherFirst);
  const gap = difference(otherFirst, first);
  const denominator = cross(direction, otherDirection);
  if (denominator !== 0) {
    const at = cross(gap, otherDirection) / denominator;
    const otherAt = cross(gap, direction) / denominator;
    if (0 <= at && at <= 1 && 0 <= otherAt && otherAt <= 1) {
      return {distance: 0, interior: at > 0 && at < 1 && otherAt > 0 && otherAt < 1};
    }
  }
  const project = (point: Point, start: Point, delta: Point) => {
    const relative = difference(point, start);
    const squaredLength = dot(delta, delta);
    const ratio = squaredLength === 0 ? 0 : dot(relative, delta) / squaredLength;
    const at = Math.max(0, Math.min(1, ratio));
    return {
      distance: Math.hypot(relative[0] - at * delta[0], relative[1] - at * delta[1]),
      interior: at > 1e-6 && at < 1 - 1e-6
    };
  };
  const distances = [
    project(first, otherFirst, otherDirection),
    project(last, otherFirst, otherDirection),
    project(otherFirst, first, direction),
    project(otherLast, first, direction)
  ];
  const distance = Math.min(...distances.map(candidate => candidate.distance));
  return {
    distance,
    interior: distances.some(
      candidate => candidate.interior && candidate.distance <= distance + 1e-6
    )
  };
}

function lineDistance(first: Point[], second: Point[]) {
  let distance = Infinity;
  let interior = false;
  for (let left = 1; left < first.length; left++) {
    for (let right = 1; right < second.length; right++) {
      const candidate = segmentDistance(
        first[left - 1],
        first[left],
        second[right - 1],
        second[right]
      );
      if (candidate.distance < distance - 1e-6) interior = false;
      if (candidate.interior && candidate.distance <= distance + 1e-6) interior = true;
      distance = Math.min(distance, candidate.distance);
    }
  }
  return {distance, interior};
}

function getSameFamilyDistances(streets: Awaited<ReturnType<typeof readStreets>>) {
  return streets.flatMap((street, index) =>
    streets
      .slice(index + 1)
      .filter(other => other.id % 2 === street.id % 2)
      .map(other => lineDistance(street.points, other.points))
  );
}

it('nodes the two affine-aligned hyperstreamlines into a reciprocal four-way CSR', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const fixture = createFixture(device, GRID_SCENE, {route: true});
  try {
    fixture.encode();
    const streets = await compareLines(fixture, GRID_SCENE);
    await compareField(fixture, GRID_SCENE);
    expect(
      await fixture.status([
        'line-overflow',
        'line-candidate-overflow',
        'validity',
        'iterations',
        'converged',
        'limit',
        'approximation',
        'complete',
        'network-overflow',
        'network-uncertain',
        'node-count',
        'piece-count'
      ])
    ).toEqual([0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 5, 4]);
    const centersAndEnds = [
      streets[0].points[streets[0].seedOffset],
      ...streets.flatMap(street => [street.points[0], street.points.at(-1)!])
    ];
    const positions = await fixture.floats('node-positions', 10);
    const nodes = centersAndEnds.map(([horizontal, vertical]) =>
      centersAndEnds.findIndex(
        (_, node) =>
          Math.abs(positions[2 * node] - horizontal) < 0.00002 &&
          Math.abs(positions[2 * node + 1] - vertical) < 0.00002
      )
    );
    expect(new Set(nodes).size).toBe(5);
    expect(nodes).not.toContain(-1);
    const [center, ...ends] = nodes;
    const offsets = await fixture.integers('csr-offsets');
    const neighbors = await fixture.integers('csr-neighbors', 8);
    expect(neighbors.slice(offsets[center], offsets[center + 1]).sort()).toEqual(
      ends.slice().sort()
    );
    for (const end of ends)
      expect(neighbors.slice(offsets[end], offsets[end + 1])).toEqual([center]);
    expect(offsets.slice(5).every(offset => offset === 8)).toBe(true);
    compareFloats(await fixture.floats('csr-weights', 8), Array(8).fill(1.5));
    expect(await fixture.integers('piece-source-ids', 4)).toEqual([0, 0, 1, 1]);
    const costs = await fixture.floats('route-costs');
    compareFloats(
      costs.slice(0, 5),
      [0, 1, 2, 3, 4].map(node => (node === 0 ? 0 : center === 0 || node === center ? 1.5 : 3))
    );
    expect(costs[5]).toBe(Infinity);
    expect(await fixture.status(['source-complete'])).toEqual([1]);

    // With a two-unit cell anchored at the minimum endpoint, west and south now
    // share the crossing's cell. Their two reciprocal edges become one-entry loops.
    fixture.update('tolerance', Float32Array.of(2));
    fixture.encode();
    await compareLines(fixture, GRID_SCENE);
    expect(await fixture.status(['node-count', 'piece-count', 'network-overflow'])).toEqual([
      3, 4, 0
    ]);
    expect((await fixture.integers('csr-offsets'))[3]).toBe(6);
  } finally {
    fixture.destroy();
  }
});

it('replays across land, water-mask flags, an invalid parameter and restored inputs', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const water = Uint32Array.from({length: 36}, (_, index) => Number(index % 6 === 4));
  const waterValidity = new Uint32Array(36).fill(1);
  const scene = {...GRID_SCENE, stepsPerDirection: 8, water, waterValidity};
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    const masked = await compareLines(fixture, scene);
    expect(masked[0].points.at(-1)![0]).toBeLessThan(11);
    await compareField(fixture, scene);

    const dry = {...scene, water: new Uint32Array(36)};
    fixture.update('water', dry.water);
    fixture.encode();
    const unmasked = await compareLines(fixture, dry);
    expect(unmasked[0].points.at(-1)![0]).toBe(12);

    waterValidity[3 * 6 + 3] = 0;
    fixture.update('water-validity', waterValidity);
    fixture.encode();
    await compareLines(fixture, dry);
    expect(
      await fixture.status(['line-count', 'validity', 'iterations', 'converged', 'complete'])
    ).toEqual([0, 1, 0, 1, 1]);

    const parameters = getGPUTensorFieldStreetTracingParameterValues(scene.settings, scene.grid);
    parameters[8] = NaN;
    fixture.update('parameters', parameters);
    fixture.encode();
    expect(
      await fixture.status([
        'line-count',
        'node-count',
        'validity',
        'iterations',
        'converged',
        'limit',
        'complete',
        'network-overflow',
        'piece-candidate-overflow'
      ])
    ).toEqual([0, 0, 0, 0, 0, 0, 0, 1, 0]);
    expect((await fixture.floats('eigenvectors')).every(Number.isNaN)).toBe(true);
    expect(await fixture.integers('line-offsets')).toEqual([0, 0, 0]);

    waterValidity.fill(1);
    fixture.update('water-validity', waterValidity);
    fixture.update('water', water);
    fixture.update(
      'parameters',
      getGPUTensorFieldStreetTracingParameterValues(scene.settings, scene.grid)
    );
    fixture.encode();
    await compareLines(fixture, scene);
    expect(
      await fixture.status([
        'validity',
        'iterations',
        'converged',
        'limit',
        'complete',
        'network-overflow'
      ])
    ).toEqual([1, 1, 1, 0, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the inverse-transpose affine for terrain gradients and refuses slopes above the limit', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  // Point pixels, a sheared and reflected affine, and H = 2 column + 3 row.
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {...GRID_SCENE.grid, affine: [2, 0.5, 0, 0, -1, 6], pixelInterpretation: 'point'},
    settings: {...GRID_SCENE.settings, terrainWeight: 1, maximumSlope: 4},
    elevations: Float32Array.from(
      {length: 36},
      (_, index) => 2 * (index % 6) + 3 * Math.floor(index / 6)
    ),
    heightValidity: new Uint32Array(36).fill(1),
    elements: undefined
  };
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    expect(await compareLines(fixture, scene)).toHaveLength(2);
    await compareField(fixture, scene);
    const steep = {...scene, settings: {...scene.settings, maximumSlope: 2}};
    fixture.update(
      'parameters',
      getGPUTensorFieldStreetTracingParameterValues(steep.settings, steep.grid)
    );
    fixture.encode();
    expect(await compareLines(fixture, steep)).toEqual([]);
    await compareField(fixture, steep);

    // A missing axial neighbor invalidates the center gradient even when the center is valid.
    scene.heightValidity![3 * 6 + 4] = 0;
    fixture.update('height-validity', scene.heightValidity!);
    fixture.update(
      'parameters',
      getGPUTensorFieldStreetTracingParameterValues(scene.settings, scene.grid)
    );
    fixture.encode();
    expect(await compareLines(fixture, scene)).toEqual([]);
    await compareField(fixture, scene);
  } finally {
    fixture.destroy();
  }
});

it('blends a decaying radial basis with a grid basis and replays distinct Philox seeds', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {width: 9, height: 9, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    settings: {...GRID_SCENE.settings, seedJitter: 0.15},
    elements: [
      {kind: 'grid', center: [4.5, 4.5], angle: 0.6, weight: 0.15},
      {kind: 'radial', center: [2.25, 4.25], decay: 0.12}
    ]
  };
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    const streets = await compareLines(fixture, scene);
    expect(streets).toHaveLength(2);
    await compareField(fixture, scene);
    const [positionCount] = await fixture.status(['position-count']);
    const original = await fixture.floats('line-positions', 2 * positionCount);
    const changed = {...scene, seed: 177};
    fixture.update('seed', Uint32Array.of(changed.seed));
    fixture.encode();
    await compareLines(fixture, changed);
    expect(await fixture.floats('line-positions', 2 * positionCount)).not.toEqual(original);
    fixture.update('seed', Uint32Array.of(scene.seed));
    fixture.encode();
    expect(await fixture.floats('line-positions', 2 * positionCount)).toEqual(original);

    const singular: ReferenceScene = {
      ...scene,
      settings: {...scene.settings, seedJitter: 0},
      elements: [
        {kind: 'grid', center: [0, 0], angle: 0, weight: 0},
        {kind: 'radial', center: [4.5, 4.5], decay: 0.12}
      ]
    };
    fixture.update(
      'parameters',
      getGPUTensorFieldStreetTracingParameterValues(singular.settings, singular.grid)
    );
    fixture.update('basis', getGPUTensorStreetBasisValues(singular.elements!));
    fixture.encode();
    expect(await compareLines(fixture, singular)).toEqual([]);
    await compareField(fixture, singular);
  } finally {
    fixture.destroy();
  }
});

it('admits distinct same-family paths while maintaining the chosen ground separation', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {width: 12, height: 12, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    settings: {...GRID_SCENE.settings, separationDistance: 0.5},
    elements: [{kind: 'grid', center: [0, 0], angle: Math.atan(0.5)}],
    seedRows: 3,
    stepsPerDirection: 8
  };
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    await compareLines(fixture, scene);
    const streets = await readStreets(fixture);
    const major = streets.filter(street => street.id % 2 === 0);
    expect(major).toHaveLength(3);
    const distances = getSameFamilyDistances(streets);
    for (const {distance} of distances) {
      expect(Number.isFinite(distance)).toBe(true);
      expect(distance).toBeGreaterThanOrEqual(scene.settings.separationDistance - 1e-6);
    }
    const nearest = lineDistance(major[0].points, major[1].points);
    expect(nearest.interior).toBe(true);
    expect(nearest.distance).toBeCloseTo(8 / Math.sqrt(5), 4);
  } finally {
    fixture.destroy();
  }
});

it('rejects a packed large origin that would collapse two streets and preserves spacing with a local origin', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {width: 8, height: 4, affine: [1, 0, 0, 0, 1 / 32, 4000000], pixelInterpretation: 'area'},
    settings: {
      stepLength: 1 / 64,
      separationDistance: 0.01,
      seedJitter: 0,
      localOrigin: [0, 4000000]
    },
    seedRows: 2
  };
  const fixture = createFixture(device, scene);
  try {
    const parameters = getGPUTensorFieldStreetTracingParameterValues(scene.settings, scene.grid);
    const malformed = parameters.slice();
    malformed[1] = 4000000;
    fixture.update('parameters', malformed);
    fixture.encode();
    expect(await fixture.status(['validity', 'complete', 'line-count', 'node-count'])).toEqual([
      0, 0, 0, 0
    ]);
    fixture.update('parameters', parameters);
    fixture.encode();
    const streets = await readStreets(fixture);
    const major = streets.filter(street => street.id % 2 === 0);
    expect(major).toHaveLength(2);
    expect(lineDistance(major[0].points, major[1].points).distance).toBeCloseTo(1 / 16, 6);
    for (const {distance} of getSameFamilyDistances(streets)) {
      expect(distance).toBeGreaterThanOrEqual(scene.settings.separationDistance);
    }
    expect(await fixture.status(['validity', 'converged'])).toEqual([1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('stops a minor spoke at a radial singularity between integration samples', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {width: 6, height: 5, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    elements: [{kind: 'radial', center: [3.5, 2.5]}]
  };
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    await compareLines(fixture, scene);
    const spoke = (await readStreets(fixture)).find(street => street.id === 1);
    expect(spoke).toBeDefined();
    expect(Math.max(...spoke!.points.map(point => point[0]))).toBeCloseTo(3.375, 6);
  } finally {
    fixture.destroy();
  }
});

it('closes a radial ring exactly once even when both arms have time for several laps', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const center: Point = [8, 12];
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {width: 24, height: 24, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    elements: [{kind: 'radial', center}],
    stepsPerDirection: 128
  };
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    const ring = (await readStreets(fixture)).find(street => street.id === 0);
    expect(ring).toBeDefined();
    const points = ring!.points;
    expect(points.at(-1)).toEqual(points[0]);
    let angle = 0;
    let length = 0;
    for (let index = 1; index < points.length; index++) {
      const first = difference(points[index - 1], center);
      const last = difference(points[index], center);
      angle += Math.atan2(cross(first, last), dot(first, last));
      length += Math.hypot(...difference(last, first));
    }
    expect(Math.abs(angle / (2 * Math.PI))).toBeCloseTo(1, 5);
    expect(Math.abs(length - 8 * Math.PI)).toBeLessThan(0.75);
    expect(points.length).toBeLessThan(80);
  } finally {
    fixture.destroy();
  }
});

it('has an empty street result at a singular seed between four raster samples', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {width: 6, height: 6, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    elements: [{kind: 'radial', center: [3, 3]}]
  };
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    // Each diagonal term is zero and the four cross terms cancel at the seed.
    expect(computeStreetReference(scene).streets).toEqual([]);
    expect(await readStreets(fixture)).toEqual([]);
    expect(await fixture.status(['validity', 'iterations', 'converged', 'complete'])).toEqual([
      1, 0, 1, 1
    ]);
  } finally {
    fixture.destroy();
  }
});

it('clears geometry and completeness for malformed grid directions and restores valid replay', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const fixture = createFixture(device, GRID_SCENE);
  try {
    fixture.encode();
    const initial = await readStreets(fixture);
    expect(initial).toHaveLength(2);
    expect(await fixture.status(['validity', 'complete'])).toEqual([1, 1]);
    for (const direction of [
      [0, 0],
      [1, 1]
    ]) {
      fixture.update('basis', Float32Array.of(0, 0, ...direction, 1, 0, 0, 0));
      fixture.encode();
      expect(await readStreets(fixture)).toEqual([]);
      expect(await fixture.integers('line-offsets')).toEqual([0, 0, 0]);
      expect((await fixture.floats('eigenvectors')).every(Number.isNaN)).toBe(true);
      expect(
        await fixture.status([
          'validity',
          'converged',
          'complete',
          'node-count',
          'network-overflow'
        ])
      ).toEqual([0, 0, 0, 0, 1]);
    }
    fixture.update('basis', getGPUTensorStreetBasisValues(GRID_SCENE.elements!));
    fixture.encode();
    expect(await readStreets(fixture)).toEqual(initial);
    expect(
      await fixture.status(['validity', 'converged', 'complete', 'node-count', 'network-overflow'])
    ).toEqual([1, 1, 1, 5, 0]);
  } finally {
    fixture.destroy();
  }
});

it('treats elevations beyond the documented raw magnitude limit as missing stencil samples', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const heightRamp = (magnitude: number) =>
    Float32Array.from({length: 9}, (_, index) => ((index % 3) - 1) * magnitude);
  const scene: ReferenceScene = {
    ...GRID_SCENE,
    grid: {width: 3, height: 3, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    settings: {...GRID_SCENE.settings, maximumSlope: 3000},
    elevationScale: 1e-35,
    elevations: heightRamp(2e38)
  };
  const fixture = createFixture(device, scene);
  try {
    fixture.encode();
    expect(await readStreets(fixture)).toEqual([]);
    expect((await fixture.floats('eigenvectors')).every(Number.isNaN)).toBe(true);
    fixture.update('height', heightRamp(1e38));
    fixture.encode();
    expect(await readStreets(fixture)).toHaveLength(2);
    expect((await fixture.floats('eigenvectors')).every(Number.isFinite)).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('keeps converged same-family lines separated and propagates budget and capacity loss into the CSR handoff', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const scene = {
    ...GRID_SCENE,
    seedRows: 2,
    settings: {...GRID_SCENE.settings, separationDistance: 4}
  };
  const statusNames = [
    'line-count',
    'line-required',
    'line-overflow',
    'line-candidate-overflow',
    'iterations',
    'converged',
    'limit',
    'complete',
    'network-overflow',
    'piece-candidate-overflow'
  ];
  for (const [options, expected] of [
    [{maximumIterations: 2}, [2, 2, 0, 0, 2, 1, 0, 1, 0, 0]],
    [{maximumIterations: 1, route: true}, [2, 2, 0, 1, 1, 0, 1, 0, 1, 1]],
    [{maximumIterations: 0}, [0, 0, 0, 1, 0, 0, 1, 0, 1, 1]],
    [{maximumIterations: 2, positionCapacity: 8}, [0, 2, 1, 0, 2, 1, 0, 0, 1, 1]],
    [{maximumIterations: 2, pieceCapacity: 1}, [2, 2, 0, 0, 2, 1, 0, 0, 1, 0]]
  ] as const) {
    const fixture = createFixture(device, scene, options);
    try {
      fixture.encode();
      expect(await fixture.status(statusNames)).toEqual(expected);
      if ('route' in options) expect(await fixture.status(['source-complete'])).toEqual([0]);
      if (expected[0] !== 0) await compareLines(fixture, scene);
    } finally {
      fixture.destroy();
    }
  }
});
