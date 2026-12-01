// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatOutlierDetection,
  GPUSplatToMesh,
  GPUSplatToVoxelGrid,
  getGPUSplatToVoxelGridParameterValues,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';

type SceneColumns = {
  positions: Float32Array;
  scales: Float32Array;
  rotations: Float32Array;
  opacities: Float32Array;
  mask?: Uint32Array;
};

async function makeVoxelFixture(grid: GPUSplatVoxelGrid, columns: SceneColumns) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const positions = fixture.view('float32x3', columns.positions);
  const scales = fixture.view('float32x3', columns.scales);
  const rotations = fixture.view('float32', columns.rotations);
  const opacities = fixture.view('float32', columns.opacities);
  const mask = columns.mask ? fixture.view('uint32', columns.mask) : undefined;
  const cellCount = grid.dimensions.reduce((product, dimension) => product * dimension, 1);
  const density = fixture.view('float32', new Float32Array(cellCount).fill(NaN));
  const occupancy = fixture.view('float32', new Float32Array(cellCount).fill(NaN));
  const count = fixture.view('uint32', new Uint32Array(cellCount).fill(0xffffffff));
  const statusWord = () => fixture.view('uint32', new Uint32Array([0xffffffff]));
  const status = {
    invalidCount: statusWord(),
    candidateOverflow: statusWord(),
    approximation: statusWord(),
    unresolvedCount: statusWord(),
    complete: statusWord()
  };
  // The spatial test fixture owns all buffers. Create the packed vec4 view over its scalar buffer.
  const rotationView = fixture.graph.createDataView(rotations.view.buffer, {
    format: 'float32x4',
    length: columns.opacities.length
  });
  return {
    ...fixture,
    density,
    occupancy,
    count,
    rotations,
    scales,
    opacities,
    mask,
    async readStatus() {
      return Object.fromEntries(
        await Promise.all(
          Object.entries(status).map(async ([name, {buffer}]) => [
            name,
            (await readIntegers(buffer))[0]
          ])
        )
      );
    },
    props: {
      scene: {
        positions: positions.view,
        scales: scales.view,
        rotations: rotationView,
        opacities: opacities.view,
        mask: mask?.view
      },
      grid,
      output: {
        density: density.view,
        occupancy: occupancy.view,
        count: count.view,
        status: {
          invalidCount: status.invalidCount.view,
          candidateOverflow: status.candidateOverflow.view,
          approximation: status.approximation.view,
          unresolvedCount: status.unresolvedCount.view,
          complete: status.complete.view
        }
      }
    }
  };
}

function expectNear(actual: number, expected: number, tolerance: number, context: string) {
  expect(Number.isFinite(actual), `${context}: received ${actual}, expected ${expected}`).toBe(
    true
  );
  expect(
    Math.abs(actual - expected),
    `${context}: received ${actual}, expected ${expected}, tolerance ${tolerance}`
  ).toBeLessThanOrEqual(tolerance);
}

const COMPLETE_STATUS = {
  invalidCount: 0,
  candidateOverflow: 0,
  approximation: 0,
  unresolvedCount: 0,
  complete: 1
};

it('matches single, overlapping and rotated Gaussian closed forms at voxel centres', async () => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [3, 3, 2]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array(6),
    scales: new Float32Array(6).fill(1),
    rotations: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]),
    opacities: new Float32Array([0.5, 0.5]),
    mask: new Uint32Array([1, 0])
  });
  try {
    fixture.graph.add(new GPUSplatToVoxelGrid(fixture.props));
    // Absolute error allows a few float32 ulps for the Gaussian and exp/log evaluations.
    const tolerance = 2e-6;
    await fixture.run();
    const singleDensity = await readFloats(fixture.density.buffer);
    expectNear(singleDensity[0], 0.5, tolerance, 'centre');
    // The displacements are one cell along x, y and z. Corner sampling and z-fastest
    // indexing (which would put a diagonal sample at index 3) fail these checks.
    for (const index of [1, 3, 9]) {
      expectNear(singleDensity[index], 0.5 * Math.exp(-0.5), tolerance, `axis neighbour ${index}`);
    }
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);

    fixture.mask?.buffer.write(new Uint32Array([1, 1]));
    await fixture.run();
    expectNear((await readFloats(fixture.density.buffer))[0], 1, tolerance, 'two splats density');
    // Adding or averaging alpha instead of multiplying transmittance fails at the centre.
    expectNear(
      (await readFloats(fixture.occupancy.buffer))[0],
      1 - 0.5 ** 2,
      tolerance,
      'two splats occupancy'
    );
    expect((await readIntegers(fixture.count.buffer))[0]).toBe(2);

    fixture.mask?.buffer.write(new Uint32Array([1, 0]));
    fixture.scales.buffer.write(new Float32Array([0.5, 1.5, 0.5, 1, 1, 1]));
    await fixture.run();
    const original = await readFloats(fixture.density.buffer);
    const shortAxis = 0.5 * Math.exp(-0.5 * (1 / 0.5) ** 2);
    const longAxis = 0.5 * Math.exp(-0.5 * (1 / 1.5) ** 2);
    expectNear(original[1], shortAxis, tolerance, 'short x axis');
    expectNear(original[3], longAxis, tolerance, 'long y axis');
    // Use a non-unit [w, x, y, z] quaternion. Ignoring normalization or orientation
    // leaves the narrow and wide profiles in the wrong directions.
    fixture.rotations.buffer.write(new Float32Array([2, 0, 0, 2, 1, 0, 0, 0]));
    await fixture.run();
    const rotated = await readFloats(fixture.density.buffer);
    expectNear(rotated[1], longAxis, tolerance, 'rotated long x axis');
    expectNear(rotated[3], shortAxis, tolerance, 'rotated short y axis');

    fixture.opacities.buffer.write(new Float32Array([1, 0.5]));
    await fixture.run();
    expectNear((await readFloats(fixture.density.buffer))[0], 1, tolerance, 'uncapped density');
    expectNear(
      (await readFloats(fixture.occupancy.buffer))[0],
      0.99,
      tolerance,
      'capped occupancy'
    );
  } finally {
    fixture.destroy();
  }
});

type Vector3 = [number, number, number];

function cross(first: Vector3, second: Vector3): Vector3 {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function evaluateFieldOnCPU(
  grid: GPUSplatVoxelGrid,
  columns: SceneColumns,
  support: number,
  threshold: number
) {
  // Float64 exhaustive voxel/row loop. Inverse rotation uses quaternion conjugation and
  // double cross products, independent of the shader's matrix and footprint traversal.
  const result = [];
  const [width, height, depth] = grid.dimensions;
  for (let layer = 0; layer < depth; layer++) {
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const centre = [column, row, layer].map(
          (coordinate, axis) => grid.origin[axis] + (coordinate + 0.5) * grid.cellSize
        );
        let density = 0;
        let transmittance = 1;
        let count = 0;
        for (let splat = 0; splat < columns.opacities.length; splat++) {
          const offset = centre.map(
            (coordinate, axis) => coordinate - columns.positions[splat * 3 + axis]
          ) as Vector3;
          const [scalar, first, second, third] = columns.rotations.subarray(
            splat * 4,
            splat * 4 + 4
          );
          const length = Math.hypot(scalar, first, second, third);
          const imaginary: Vector3 = [-first / length, -second / length, -third / length];
          const firstCross = cross(imaginary, offset);
          const secondCross = cross(imaginary, firstCross);
          const mahalanobisSquared = offset.reduce((sum, value, axis) => {
            const local = value + 2 * ((scalar / length) * firstCross[axis] + secondCross[axis]);
            return sum + (local / columns.scales[splat * 3 + axis]) ** 2;
          }, 0);
          if (mahalanobisSquared > support ** 2) continue;
          const term = columns.opacities[splat] * Math.exp(-0.5 * mahalanobisSquared);
          density += term;
          transmittance *= 1 - Math.min(0.99, term);
          count += Number(term >= threshold);
        }
        result.push({density, occupancy: 1 - transmittance, count});
      }
    }
  }
  return result;
}

it('matches a seeded float64 brute-force scene and is bitwise stable on replay', async () => {
  const grid = {origin: [-2, -2, -2], cellSize: 0.5, dimensions: [9, 8, 7]} as const;
  let state = 0x9f349765;
  function random() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  }
  const rows = 100;
  const columns = {
    positions: Float32Array.from({length: rows * 3}, () => random() * 5 - 2.5),
    scales: Float32Array.from({length: rows * 3}, () => 0.2 + random() * 0.7),
    rotations: Float32Array.from({length: rows * 4}, () => random() * 2 - 1),
    opacities: Float32Array.from({length: rows}, () => random() * 0.9 + 0.1)
  };
  const supportSigma = 3;
  const minimumAlpha = 0.25;
  const fixture = await makeVoxelFixture(grid, columns);
  try {
    fixture.graph.add(new GPUSplatToVoxelGrid({...fixture.props, supportSigma, minimumAlpha}));
    await fixture.run();
    const density = await readFloats(fixture.density.buffer);
    const occupancy = await readFloats(fixture.occupancy.buffer);
    const counts = await readIntegers(fixture.count.buffer);
    const expected = evaluateFieldOnCPU(grid, columns, supportSigma, minimumAlpha);
    // h=7 for 100 rows. Unit = 2^(E+1+h-95), with E=0 for density (bound 1)
    // and E=2 for log depth (bound 5). Each term rounds by at most half a unit.
    // Exp(-x) on nonnegative x is 1-Lipschitz, so occupancy has the same bound.
    // Allow 1e-4 absolute (100 * 1e-6) for float32 rotation, exp/log and decode.
    const densityTolerance = 50 * 2 ** -87 + 1e-4;
    const occupancyTolerance = 50 * 2 ** -85 + 1e-4;
    for (const [index, reference] of expected.entries()) {
      expectNear(density[index], reference.density, densityTolerance, `density cell ${index}`);
      expectNear(
        occupancy[index],
        reference.occupancy,
        occupancyTolerance,
        `occupancy cell ${index}`
      );
      expect(counts[index], `count cell ${index}: ${counts[index]} vs ${reference.count}`).toBe(
        reference.count
      );
    }
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);

    const outputs = [fixture.density.buffer, fixture.occupancy.buffer, fixture.count.buffer];
    const firstBits = await Promise.all(outputs.map(buffer => readIntegers(buffer)));
    await fixture.run();
    const secondBits = await Promise.all(outputs.map(buffer => readIntegers(buffer)));
    expect(secondBits, 'density, occupancy and count bits after replay').toEqual(firstBits);
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it('reports truncated rows and invalid input, then rewrites every word when frame parameters change', async () => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [11, 1, 1]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array(9),
    scales: new Float32Array([20, 1, 1, 20, 1, 1, 1, 0, 1]),
    rotations: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    opacities: new Float32Array([0.5, 0.5, 1]),
    mask: new Uint32Array([1, 1, 1])
  });
  try {
    const parameters = fixture.view('float32', getGPUSplatToVoxelGridParameterValues({}, grid));
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        ...fixture.props,
        parameters: parameters.view,
        maximumReachCells: 2
      })
    );
    await fixture.run();
    expect(await fixture.readStatus()).toEqual({
      invalidCount: 1,
      candidateOverflow: 1,
      approximation: 1,
      unresolvedCount: 2,
      complete: 0
    });
    expect(await readIntegers(fixture.count.buffer)).toEqual([2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0]);

    const movedGrid = {...grid, origin: [-0.75, -0.25, -0.25] as const, cellSize: 0.5};
    parameters.buffer.write(
      getGPUSplatToVoxelGridParameterValues({supportSigma: 0.02, minimumAlpha: 0.75}, movedGrid)
    );
    fixture.mask?.buffer.write(new Uint32Array([1, 0, 0]));
    // The only in-support centre is now column 1. The alpha threshold applies only to count.
    // All expected values are exactly representable except exp/log's float32 evaluation.
    await fixture.run();
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
    const expected = [0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const density = await readFloats(fixture.density.buffer);
    const occupancy = await readFloats(fixture.occupancy.buffer);
    for (const [index, value] of expected.entries()) {
      expectNear(density[index], value, 2e-6, `replayed density cell ${index}`);
      expectNear(occupancy[index], value, 2e-6, `replayed occupancy cell ${index}`);
    }
    expect(await readIntegers(fixture.count.buffer)).toEqual(new Array<number>(11).fill(0));
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'an exact three-sigma centre at a non-binary grid quotient',
    grid: {origin: [0, 0, 0], cellSize: 5, dimensions: [2, 1, 1]} as const,
    position: [7.125, 2.5, 2.5],
    scale: 0.125,
    index: 1,
    expected: Math.exp(-4.5),
    count: 1
  },
  {
    name: 'a centre just outside support near a far grid edge',
    grid: {origin: [-4128, -32, -32], cellSize: 64, dimensions: [65, 1, 1]} as const,
    position: [0.003125, 0, 0],
    scale: 0.001,
    index: 64,
    expected: 0,
    count: 0
  },
  {
    name: 'a small offset between opposite-sign scene coordinates',
    grid: {origin: [-4160, -64, -64], cellSize: 128, dimensions: [65, 1, 1]} as const,
    position: [4096 - 2 ** -12, 0, 0],
    scale: 2 ** -13,
    index: 64,
    expected: Math.exp(-2),
    count: 1
  }
])('evaluates scene-space displacement at $name', async ({
  grid,
  position,
  scale,
  index,
  expected,
  count
}) => {
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array(position),
    scales: new Float32Array(3).fill(scale),
    rotations: new Float32Array([1, 0, 0, 0]),
    opacities: new Float32Array([1])
  });
  try {
    fixture.graph.add(new GPUSplatToVoxelGrid(fixture.props));
    await fixture.run();
    // The first two x offsets are 0.375 and approximately -0.003125. Using rounded
    // grid coordinates reverses those classifications. The last offset is 2^-12
    // and disappears if the two large opposite-sign coordinates are subtracted first.
    const density = (await readFloats(fixture.density.buffer))[index];
    const occupancy = (await readFloats(fixture.occupancy.buffer))[index];
    const actualCount = (await readIntegers(fixture.count.buffer))[index];
    // Absolute tolerance covers the float32 exponential, logarithm and occupancy decode.
    expectNear(density, expected, 5e-7, `support density at cell ${index}`);
    expectNear(occupancy, expected, 5e-7, `support occupancy at cell ${index}`);
    expect(actualCount, `support count at cell ${index}, density ${density}`).toBe(count);
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it('keeps the completeness certificate when padding alone adds a centre outside the reach', async () => {
  const position = 1 - 2 ** -22;
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [3, 1, 1]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array([position, 0, 0]),
    scales: new Float32Array([1, 1, 1]),
    rotations: new Float32Array([1, 0, 0, 0]),
    opacities: new Float32Array([1])
  });
  try {
    fixture.graph.add(
      new GPUSplatToVoxelGrid({...fixture.props, maximumReachCells: 1, supportSigma: 1})
    );
    await fixture.run();
    // The padded box includes centre 2, but its physical displacement exceeds one sigma.
    const expected = [Math.exp(-0.5 * position ** 2), Math.exp(-0.5 * (1 - position) ** 2), 0];
    const density = await readFloats(fixture.density.buffer);
    const occupancy = await readFloats(fixture.occupancy.buffer);
    for (const [index, term] of expected.entries()) {
      expectNear(density[index], term, 2e-6, `reach density at cell ${index}`);
      expectNear(occupancy[index], Math.min(0.99, term), 2e-6, `reach occupancy at cell ${index}`);
    }
    expect(await readIntegers(fixture.count.buffer)).toEqual([1, 1, 0]);
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it('withholds the certificate for malformed raw parameter words and recovers on replay', async () => {
  const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array([0.5, 0.5, 0.5]),
    scales: new Float32Array([1, 1, 1]),
    rotations: new Float32Array([1, 0, 0, 0]),
    opacities: new Float32Array([1])
  });
  try {
    const valid = getGPUSplatToVoxelGridParameterValues({minimumAlpha: 0.25}, grid);
    const runtime = fixture.view('float32', valid);
    fixture.graph.add(new GPUSplatToVoxelGrid({...fixture.props, parameters: runtime.view}));
    await fixture.run();
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
    expect(await readIntegers(fixture.count.buffer)).toEqual([1]);

    for (const [name, words] of [
      ['zero cell size', [0, 0, 0, 0, 3, 0.25]],
      ['subnormal cell size', [0, 0, 0, 2 ** -127, 3, 0.25]],
      ['nonfinite minimum alpha', [0, 0, 0, 1, 3, NaN]]
    ] as const) {
      runtime.buffer.write(new Float32Array(words));
      await fixture.run();
      expect(await fixture.readStatus(), name).toEqual({
        ...COMPLETE_STATUS,
        candidateOverflow: 1,
        complete: 0
      });
      expect(await readFloats(fixture.density.buffer), name).toEqual([0]);
      expect(await readFloats(fixture.occupancy.buffer), name).toEqual([0]);
      expect(await readIntegers(fixture.count.buffer), name).toEqual([0]);
    }

    runtime.buffer.write(valid);
    await fixture.run();
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
    expect(await readFloats(fixture.density.buffer)).toEqual([1]);
    expectNear((await readFloats(fixture.occupancy.buffer))[0], 0.99, 2e-6, 'recovered occupancy');
    expect(await readIntegers(fixture.count.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('passes invalid live voxel settings to Mesh through the completeness certificate', async () => {
  const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array([0.5, 0.5, 0.5]),
    scales: new Float32Array([0.25, 0.25, 0.25]),
    rotations: new Float32Array([1, 0, 0, 0]),
    opacities: new Float32Array([1])
  });
  try {
    const {output} = fixture.props;
    const valid = getGPUSplatToVoxelGridParameterValues({}, grid);
    const parameters = fixture.view('float32', valid);
    fixture.graph.add(new GPUSplatToVoxelGrid({...fixture.props, parameters: parameters.view}));
    const statusWord = () => fixture.view('uint32', new Uint32Array([0xffffffff]));
    const count = statusWord();
    const requiredCount = statusWord();
    const overflow = statusWord();
    const candidateOverflow = statusWord();
    const complete = statusWord();
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: output.density,
        fieldStatus: {complete: output.status.complete},
        isovalue: 0.5,
        output: {
          positions: fixture.view('float32x3', new Float32Array(9)).view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            candidateOverflow: candidateOverflow.view,
            complete: complete.view
          }
        }
      })
    );
    const invalid = new Float32Array(valid);
    invalid[3] = 0;
    for (const [words, loss] of [
      [valid, 0],
      [invalid, 1],
      [valid, 0]
    ] as const) {
      parameters.buffer.write(words);
      await fixture.run();
      const live = 1 - loss;
      expect(await readFloats(fixture.density.buffer)).toEqual([live, 0, 0, 0, 0, 0, 0, 0]);
      expect(await fixture.readStatus()).toEqual({
        invalidCount: 0,
        unresolvedCount: 0,
        approximation: 0,
        candidateOverflow: loss,
        complete: live
      });
      expect(await readIntegers(count.buffer)).toEqual([live]);
      expect(await readIntegers(requiredCount.buffer)).toEqual([live]);
      expect(await readIntegers(overflow.buffer)).toEqual([0]);
      expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
      expect(await readIntegers(complete.buffer)).toEqual([live]);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], scales: [2, 2, 2 ** -30], dimensions: [1, 1, 2] as const},
  {rotation: [1, 7, 5, 5], scales: [2 ** -30, 2, 2], dimensions: [2, 1, 1] as const}
])('keeps the thin-axis diagonal exactly zero for $rotation', async ({
  rotation,
  scales,
  dimensions
}) => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array(3),
    scales: Float32Array.from(scales),
    rotations: Float32Array.from(rotation),
    opacities: new Float32Array([1])
  });
  try {
    fixture.graph.add(new GPUSplatToVoxelGrid(fixture.props));
    await fixture.run();
    // The unit displacement is perpendicular to the thin axis. Both remaining scales are 2.
    const expected = Math.exp(-0.125);
    const density = await readFloats(fixture.density.buffer);
    const occupancy = await readFloats(fixture.occupancy.buffer);
    expectNear(density[1], expected, 2e-6, 'density one unit down the zero-diagonal axis');
    expectNear(occupancy[1], expected, 2e-6, 'occupancy one unit down the zero-diagonal axis');
    expect(await readIntegers(fixture.count.buffer)).toEqual([1, 1]);
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it('counts the unrounded Gaussian term at an inclusive threshold', async () => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array([0, 0, 0, 2 ** -14, 0, 0]),
    scales: new Float32Array(6).fill(1),
    rotations: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]),
    opacities: new Float32Array([0, 0.5])
  });
  try {
    fixture.graph.add(
      new GPUSplatToVoxelGrid({...fixture.props, minimumAlpha: 0.5, supportSigma: 1})
    );
    await fixture.run();
    expect(await readFloats(fixture.density.buffer)).toEqual([0.5]);
    expect(await readIntegers(fixture.count.buffer)).toEqual([0]);
    fixture.opacities.buffer.write(new Float32Array([0.5, 0.5]));
    await fixture.run();
    expect(await readFloats(fixture.density.buffer)).toEqual([1]);
    expect(await readIntegers(fixture.count.buffer)).toEqual([1]);
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it('checks coincidence against the exact voxel affine when a scene-space offset rounds to zero', async () => {
  const cellSize = 0.75 + 2 ** -23;
  const grid = {
    origin: [1, -cellSize / 2, -cellSize / 2],
    cellSize,
    dimensions: [2, 1, 1]
  } as const;
  const position = 2.125 + 2 ** -22;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array([position, 0, 0]),
    scales: new Float32Array(3).fill(1),
    rotations: new Float32Array([1, 0, 0, 0]),
    opacities: new Float32Array([0.5])
  });
  try {
    fixture.graph.add(new GPUSplatToVoxelGrid({...fixture.props, minimumAlpha: 0.5}));
    // The x offset of cell 1 is -2^-24, although rounding the intermediate affine gives zero.
    expect(1.5 * cellSize + grid.origin[0] - position).toBe(-(2 ** -24));
    await fixture.run();
    expect((await readFloats(fixture.density.buffer))[1]).toBe(0.5);
    expect(await readIntegers(fixture.count.buffer)).toEqual([0, 0]);
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'a rounded one-sigma boundary',
    grid: {origin: [0, 0, 0], cellSize: 3, dimensions: [2, 2, 2]} as const,
    position: [-1.625, 1.5, 1.5],
    scale: [3.125, 0.25, 0.25],
    rotation: [1, 0, 0, 0],
    opacity: 1,
    supportSigma: 1,
    densityAtFullReach: Math.exp(-0.5),
    densityAtLimitedReach: 0,
    fullTriangles: 1,
    limitedTriangles: 0
  },
  {
    name: 'a rotated one-sigma boundary',
    grid: {origin: [0, 0, 0], cellSize: 0.5, dimensions: [2, 2, 2]} as const,
    position: [-0.75, 0.25, 0.25],
    scale: [1, 1, 1],
    rotation: [1, 0, 0, 1],
    opacity: 1,
    supportSigma: 1,
    densityAtFullReach: Math.exp(-0.5),
    densityAtLimitedReach: 0,
    fullTriangles: 1,
    limitedTriangles: 0
  },
  {
    name: 'a broad Gaussian covering the entire grid',
    grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [3, 2, 2]} as const,
    position: [0.5, 0.5, 0.5],
    scale: [4, 4, 4],
    rotation: [1, 0, 0, 0],
    opacity: 0.9,
    supportSigma: 3,
    densityAtFullReach: 0.9,
    densityAtLimitedReach: 0.9,
    fullTriangles: 0,
    limitedTriangles: 2
  }
])('reports voxel reach loss before meshing $name', async ({
  grid,
  position,
  scale,
  rotation,
  opacity,
  supportSigma,
  densityAtFullReach,
  densityAtLimitedReach,
  fullTriangles,
  limitedTriangles
}) => {
  for (const maximumReachCells of [2, 1]) {
    const fixture = await makeVoxelFixture(grid, {
      positions: Float32Array.from(position),
      scales: Float32Array.from(scale),
      rotations: Float32Array.from(rotation),
      opacities: new Float32Array([opacity])
    });
    try {
      const limited = maximumReachCells === 1;
      fixture.graph.add(
        new GPUSplatToVoxelGrid({...fixture.props, maximumReachCells, supportSigma})
      );
      const positions = fixture.view('float32x3', new Float32Array(18));
      const count = fixture.view('uint32', new Uint32Array([0xffffffff]));
      const requiredCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
      const overflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
      const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
      fixture.graph.add(
        new GPUSplatToMesh({
          grid,
          field: fixture.density.view,
          fieldStatus: {candidateOverflow: fixture.props.output.status.candidateOverflow},
          isovalue: 0.5,
          output: {
            positions: positions.view,
            status: {
              count: count.view,
              requiredCount: requiredCount.view,
              overflow: overflow.view,
              candidateOverflow: candidateOverflow.view
            }
          }
        })
      );
      await fixture.run();
      expectNear(
        (await readFloats(fixture.density.buffer))[0],
        limited ? densityAtLimitedReach : densityAtFullReach,
        2e-6,
        `cell zero at reach ${maximumReachCells}`
      );
      expect(await fixture.readStatus()).toEqual(
        limited
          ? {
              ...COMPLETE_STATUS,
              candidateOverflow: 1,
              approximation: 1,
              unresolvedCount: 1,
              complete: 0
            }
          : COMPLETE_STATUS
      );
      const triangles = limited ? limitedTriangles : fullTriangles;
      expect(await readIntegers(count.buffer)).toEqual([triangles]);
      expect(await readIntegers(requiredCount.buffer)).toEqual([triangles]);
      expect(await readIntegers(overflow.buffer)).toEqual([0]);
      expect(await readIntegers(candidateOverflow.buffer)).toEqual([Number(limited)]);
    } finally {
      fixture.destroy();
    }
  }
});

it.each([
  1, 2
])('composes voxel and outlier status with neighbourhood capacity %i', async capacity => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]} as const;
  const rowCount = 3;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array(rowCount * 3),
    scales: new Float32Array(rowCount * 3).fill(1),
    rotations: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    opacities: new Float32Array(rowCount).fill(0.125)
  });
  try {
    const {scene} = fixture.props;
    const words = (length: number) =>
      fixture.view('uint32', new Uint32Array(length).fill(0xffffffff));
    const neighbors = {
      capacity,
      counts: words(rowCount).view,
      indices: words(rowCount * capacity).view,
      squaredDistances: fixture.view('float32', new Float32Array(rowCount * capacity)).view,
      status: words(rowCount).view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 1,
        capacity,
        output: neighbors
      })
    );
    const outlierMask = words(rowCount);
    const outlierLoss = words(1);
    const outlierStatus = {
      flaggedCount: words(1).view,
      invalidCount: words(1).view,
      candidateOverflow: outlierLoss.view
    };
    fixture.graph.add(
      new GPUSplatOutlierDetection({
        scene,
        neighbors,
        criteria: {unsupported: true},
        minimumFieldDensity: 1,
        output: {
          reasons: words(rowCount).view,
          mask: outlierMask.view,
          scores: fixture.view('float32', new Float32Array(rowCount)).view,
          rowStatus: words(rowCount).view,
          status: outlierStatus
        }
      })
    );
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        ...fixture.props,
        scene: {...scene, mask: outlierMask.view}
      })
    );
    await fixture.run();
    const incomplete = capacity === 1;
    expect(await readIntegers(outlierLoss.buffer)).toEqual([Number(incomplete)]);
    expect(await readIntegers(outlierMask.buffer)).toEqual(
      new Array(rowCount).fill(Number(incomplete))
    );
    expect(await readIntegers(fixture.count.buffer)).toEqual([incomplete ? rowCount : 0]);
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it('retains small alpha terms when 1024 identical splats accumulate in one cell', async () => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]} as const;
  const rowCount = 1024;
  const alpha = 2 ** -12 + 2 ** -25;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array(rowCount * 3),
    scales: new Float32Array(rowCount * 3).fill(1),
    rotations: Float32Array.from({length: rowCount * 4}, (_, index) => Number(index % 4 === 0)),
    opacities: new Float32Array(rowCount).fill(alpha)
  });
  try {
    const {status, occupancy} = fixture.props.output;
    fixture.graph.add(new GPUSplatToVoxelGrid({...fixture.props, output: {status, occupancy}}));
    await fixture.run();
    const expected = -Math.expm1(rowCount * Math.log1p(-alpha));
    // The exp transform is 1-Lipschitz in optical depth. Bound the series tail and the
    // signed fixed-point quantization separately. Allow six exp ulps (near 0.78) plus
    // 2e-7 for the float32 term and optical-depth decode. The old subtraction loses ~2.4e-5.
    const tolerance = rowCount * (alpha ** 9 / (9 * (1 - alpha)) + 2 ** -82) + 6 * 2 ** -24 + 2e-7;
    expectNear(
      (await readFloats(fixture.occupancy.buffer))[0],
      expected,
      tolerance,
      'small-term occupancy'
    );
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

it('gives the same x profile for normal and subnormal encodings of a quarter turn', async () => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [2, 1, 1]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array([0, 0, 0]),
    scales: new Float32Array([0.5, 1.5, 0.5]),
    rotations: new Float32Array([1, 0, 0, 1]),
    opacities: new Float32Array([0.5])
  });
  try {
    fixture.graph.add(new GPUSplatToVoxelGrid(fixture.props));
    await fixture.run();
    const expected = 0.5 * Math.exp(-0.5 * (1 / 1.5) ** 2);
    const normal = (await readFloats(fixture.density.buffer))[1];
    expectNear(normal, expected, 2e-6, 'normal quaternion x neighbour');
    fixture.rotations.buffer.write(new Float32Array([2 ** -149, 0, 0, 2 ** -149]));
    await fixture.run();
    const subnormal = (await readFloats(fixture.density.buffer))[1];
    // Float32 pre-scaling that flushes subnormal components can substitute the identity and
    // return 0.5 * exp(-2) here. The bit-decoded directions are identical.
    expectNear(subnormal, expected, 2e-6, 'subnormal quaternion x neighbour');
    expectNear(subnormal, normal, 2e-6, 'subnormal vs normal quarter turn');
    expect(await fixture.readStatus()).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});

const FIELD_SUBSETS = [
  ['density'],
  ['occupancy'],
  ['count'],
  ['density', 'occupancy'],
  ['density', 'count'],
  ['occupancy', 'count'],
  ['density', 'occupancy', 'count']
] as const;

it.each(
  FIELD_SUBSETS.map(fields => ({label: fields.join(' + '), fields}))
)('fills the optional planes for $label and counts uncapped threshold equality', async ({
  label,
  fields
}) => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]} as const;
  const fixture = await makeVoxelFixture(grid, {
    positions: new Float32Array([0, 0, 0]),
    scales: new Float32Array([1, 1, 1]),
    rotations: new Float32Array([1, 0, 0, 0]),
    opacities: new Float32Array([1])
  });
  try {
    const selected: readonly ('density' | 'occupancy' | 'count')[] = fields;
    const {output} = fixture.props;
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        ...fixture.props,
        minimumAlpha: 1,
        output: {
          status: output.status,
          density: selected.includes('density') ? output.density : undefined,
          occupancy: selected.includes('occupancy') ? output.occupancy : undefined,
          count: selected.includes('count') ? output.count : undefined
        }
      })
    );
    await fixture.run();
    if (selected.includes('density')) {
      expect(await readFloats(fixture.density.buffer), label).toEqual([1]);
    }
    if (selected.includes('occupancy')) {
      expectNear((await readFloats(fixture.occupancy.buffer))[0], 0.99, 2e-6, label);
    }
    if (selected.includes('count')) {
      // A strict comparison or using the occupancy-capped alpha yields zero.
      expect(await readIntegers(fixture.count.buffer), label).toEqual([1]);
    }
    expect(await fixture.readStatus(), label).toEqual(COMPLETE_STATUS);
  } finally {
    fixture.destroy();
  }
});
