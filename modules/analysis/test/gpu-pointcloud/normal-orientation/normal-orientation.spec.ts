// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUPointCloudNormalOrientation,
  type GPUPointCloudNormalOrientationProps,
  type GPUPointCloudNormalOrientationStatus
} from '../../../src/pointcloud-analysis/normal-orientation/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  makeEuclideanBridgeInput,
  makeNormalSignInput,
  makeOrientationInput,
  makeTiedOrientationInput,
  makeWeightedOrientationInput,
  orientNormalsOnCPU
} from './normal-orientation-reference';

const STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'candidateOverflow',
  'inputIncomplete'
] as const satisfies readonly (keyof GPUPointCloudNormalOrientationStatus)[];

function addOrientation(
  fixture: ReturnType<typeof makeSpatialFixture>,
  id: string,
  inputs: Omit<GPUPointCloudNormalOrientationProps, 'output' | 'id' | 'maximumIterations'>,
  maximumIterations?: number
) {
  const {length} = inputs.normals;
  const normals = fixture.view('float32x3', new Float32Array(3 * length).fill(NaN), 12);
  const validity = fixture.view('uint32', new Uint32Array(length).fill(42), 8);
  const componentRows = fixture.view('uint32', new Uint32Array(length).fill(42), 16);
  const statusBuffers = STATUS_FIELDS.map(
    field => [field, fixture.view('uint32', Uint32Array.of(42), 4)] as const
  );
  const status = Object.fromEntries(
    statusBuffers.map(([field, scalar]) => [field, scalar.view])
  ) as GPUPointCloudNormalOrientationStatus;
  fixture.graph.add(
    new GPUPointCloudNormalOrientation({
      ...inputs,
      id,
      maximumIterations,
      output: {
        normals: normals.view,
        validity: validity.view,
        componentRows: componentRows.view,
        status
      }
    })
  );
  return async (
    expected: ReturnType<typeof orientNormalsOnCPU>,
    {iterationCount, converged}: {iterationCount: number; converged: number}
  ) => {
    const {candidateOverflow, inputIncomplete} = expected;
    const expectedStatus = {
      complete: Number(Boolean(converged) && !candidateOverflow && !inputIncomplete),
      converged,
      iterationCount,
      iterationLimitReached: 1 - converged,
      candidateOverflow,
      inputIncomplete
    };
    const [actualNormals, actualValidity, actualComponents, ...actualStatus] = await Promise.all([
      readFloats(normals.buffer, 12),
      readIntegers(validity.buffer, 8),
      readIntegers(componentRows.buffer, 16),
      ...statusBuffers.map(([, scalar]) => readIntegers(scalar.buffer, 4))
    ]);
    // Sign flips are exact for nonzero lanes. Either signed zero represents the same direction.
    const canonicalizeZero = (value: number) => (value === 0 ? 0 : value);
    expect(actualNormals.slice(0, length * 3).map(canonicalizeZero)).toEqual(
      Array.from(expected.normals, canonicalizeZero)
    );
    expect(actualValidity.slice(0, length)).toEqual(Array.from(expected.validity));
    expect(actualComponents.slice(0, length)).toEqual(Array.from(expected.componentRows));
    expect(actualStatus).toEqual(STATUS_FIELDS.map(field => [expectedStatus[field]]));
  };
}

it('matches Kruskal on asymmetric lists and publishes the signed forest at one and zero rounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeWeightedOrientationInput();
    const normals = fixture.view('float32x3', input.normals, 12);
    const indices = fixture.view('uint32', input.indices, 16);
    const counts = fixture.view('uint32', input.counts, 8);
    const neighborhoodStatus = fixture.view('uint32', new Uint32Array(input.counts.length));
    const featureStatus = fixture.view('uint32', new Uint32Array(input.counts.length));
    const inputs = {
      normals: normals.view,
      neighbors: {
        indices: indices.view,
        counts: counts.view,
        capacity: input.capacity,
        status: neighborhoodStatus.view
      },
      featureStatus: featureStatus.view
    };
    const expectFull = addOrientation(fixture, 'full', inputs);
    const expectPartial = addOrientation(fixture, 'partial', inputs, 1);
    const expectZero = addOrientation(fixture, 'zero', inputs, 0);
    await fixture.run();

    // A single Borůvka round chooses the hand-derived strong edges in both trees, leaving
    // only the bridge 5–6 between the two partial components of the second tree.
    const partialCounts = input.counts.slice();
    partialCounts[5] = 1;
    const zeroCounts = new Uint32Array(input.counts.length);
    const zero = orientNormalsOnCPU({...input, counts: zeroCounts});
    await expectFull(orientNormalsOnCPU(input), {iterationCount: 2, converged: 1});
    await expectPartial(orientNormalsOnCPU({...input, counts: partialCounts}), {
      iterationCount: 1,
      converged: 0
    });
    await expectZero(zero, {iterationCount: 0, converged: 0});

    counts.buffer.write(zeroCounts, 8);
    await fixture.run();
    await expectFull(zero, {iterationCount: 0, converged: 1});
    await expectPartial(zero, {iterationCount: 0, converged: 1});
    await expectZero(zero, {iterationCount: 0, converged: 1});
  } finally {
    fixture.destroy();
  }
});

it('handles tied affinities, duplicate one-way slots, extreme magnitudes and loss flags on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const tied = makeTiedOrientationInput();
    const input = makeOrientationInput(
      [
        [1, 1, 0],
        [0, -1, 1],
        [-1, 0, -1],
        [2 ** 127, 0, 0],
        [-(2 ** -126), 0, 0]
      ],
      [[2], [2, 0], [0], [], [3, 3]]
    );
    expect(Array.from(input.indices.subarray(0, tied.indices.length))).toEqual(
      Array.from(tied.indices)
    );
    const normals = fixture.view('float32x3', input.normals);
    const indices = fixture.view('uint32', input.indices);
    const counts = fixture.view('uint32', input.counts);
    const featureStatus = fixture.view('uint32', new Uint32Array(input.counts.length));
    const neighborhoodStatus = fixture.view('uint32', new Uint32Array(input.counts.length));
    const expectResult = addOrientation(fixture, 'orientation', {
      normals: normals.view,
      featureStatus: featureStatus.view,
      neighbors: {
        indices: indices.view,
        counts: counts.view,
        capacity: input.capacity,
        status: neighborhoodStatus.view
      }
    });
    await fixture.run();
    await expectResult(orientNormalsOnCPU(input), {iterationCount: 1, converged: 1});

    const damaged = {
      ...input,
      normals: input.normals.slice(),
      indices: input.indices.slice(),
      counts: input.counts.slice(),
      featureStatus: Uint32Array.of(0, 0, 4, 0, 0),
      neighborhoodStatus: Uint32Array.of(0, 0, 0, 4, 2)
    };
    damaged.normals[0] = NaN;
    damaged.indices[8] = 123;
    damaged.counts[4] = 3;
    normals.buffer.write(damaged.normals);
    indices.buffer.write(damaged.indices);
    counts.buffer.write(damaged.counts);
    featureStatus.buffer.write(damaged.featureStatus);
    neighborhoodStatus.buffer.write(damaged.neighborhoodStatus);
    await fixture.run();
    await expectResult(orientNormalsOnCPU(damaged), {iterationCount: 1, converged: 1});

    normals.buffer.write(input.normals);
    indices.buffer.write(input.indices);
    counts.buffer.write(input.counts);
    featureStatus.buffer.write(new Uint32Array(input.counts.length));
    neighborhoodStatus.buffer.write(new Uint32Array(input.counts.length));
    await fixture.run();
    await expectResult(orientNormalsOnCPU(input), {iterationCount: 1, converged: 1});
  } finally {
    fixture.destroy();
  }
});

it('uses the supplied Euclidean spanning-tree bridge to orient both kNN components', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeEuclideanBridgeInput();
    const inputs = {
      normals: fixture.view('float32x3', input.normals).view,
      neighbors: {
        indices: fixture.view('uint32', input.indices).view,
        counts: fixture.view('uint32', input.counts).view,
        capacity: input.capacity
      }
    };
    const edgeOffset = 12;
    const words = Uint32Array.from(input.euclideanTreeEdges.flat());
    const treeEdges = fixture.view('uint32', words, edgeOffset);
    const euclideanTreeEdges = fixture.graph.createDataView(treeEdges.view.buffer, {
      format: 'uint32x2',
      length: input.euclideanTreeEdges.length,
      byteOffset: edgeOffset
    });
    const expectAugmented = addOrientation(fixture, 'augmented', {...inputs, euclideanTreeEdges});
    const expectLocal = addOrientation(fixture, 'local-only', inputs);
    const local = {
      normals: input.normals,
      validity: Uint32Array.of(1, 1, 1, 1),
      componentRows: Uint32Array.of(0, 0, 2, 2),
      inputIncomplete: 0,
      candidateOverflow: 0
    };
    const augmented = {
      ...local,
      normals: Float32Array.of(0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1),
      componentRows: Uint32Array.of(0, 0, 0, 0)
    };
    await fixture.run();
    await expectLocal(local, {iterationCount: 1, converged: 1});
    await expectAugmented(augmented, {iterationCount: 2, converged: 1});

    const broken = words.slice();
    broken[3] = 99;
    treeEdges.buffer.write(broken, edgeOffset);
    await fixture.run();
    await expectAugmented({...local, inputIncomplete: 1}, {iterationCount: 1, converged: 1});
    treeEdges.buffer.write(words, edgeOffset);
    await fixture.run();
    await expectAugmented(augmented, {iterationCount: 2, converged: 1});
  } finally {
    fixture.destroy();
  }
});

it('resolves dot signs lost to cancellation or underflow when scaling the axes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {input, expected} = makeNormalSignInput();
    const expectResult = addOrientation(
      fixture,
      'exact-sign',
      {
        normals: fixture.view('float32x3', input.normals, 12).view,
        neighbors: {
          indices: fixture.view('uint32', input.indices).view,
          counts: fixture.view('uint32', input.counts).view,
          capacity: input.capacity
        }
      },
      1
    );
    await fixture.run();
    await expectResult(expected, {iterationCount: 1, converged: 1});
  } finally {
    fixture.destroy();
  }
});

it('publishes each neighborhood fault independently and clears it on the next frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeOrientationInput(
      [
        [1, 0, 0],
        [-1, 0, 0]
      ],
      [[1], []],
      1
    );
    const cleanFlags = Uint32Array.of(0, 0);
    const status = fixture.view('uint32', cleanFlags, 8);
    const expectResult = addOrientation(fixture, 'independent-loss', {
      normals: fixture.view('float32x3', input.normals).view,
      neighbors: {
        indices: fixture.view('uint32', input.indices).view,
        counts: fixture.view('uint32', input.counts).view,
        capacity: input.capacity,
        status: status.view
      }
    });
    const clean = {
      normals: Float32Array.of(1, 0, 0, 1, 0, 0),
      validity: Uint32Array.of(1, 1),
      componentRows: Uint32Array.of(0, 0),
      inputIncomplete: 0,
      candidateOverflow: 0
    };
    const faults = [
      {flag: 2, expected: {...clean, candidateOverflow: 1}, iterationCount: 1},
      {flag: 4, expected: {...clean, inputIncomplete: 1}, iterationCount: 1},
      {
        flag: 1,
        expected: {
          ...clean,
          normals: Float32Array.of(1, 0, 0, 0, 0, 0),
          validity: Uint32Array.of(1, 0),
          componentRows: Uint32Array.of(0, 0xffffffff),
          inputIncomplete: 1
        },
        iterationCount: 0
      }
    ];
    await fixture.run();
    await expectResult(clean, {iterationCount: 1, converged: 1});
    for (const {flag, expected, iterationCount} of faults) {
      status.buffer.write(Uint32Array.of(0, flag), 8);
      await fixture.run();
      await expectResult(expected, {iterationCount, converged: 1});
      status.buffer.write(cleanFlags, 8);
      await fixture.run();
      await expectResult(clean, {iterationCount: 1, converged: 1});
    }
  } finally {
    fixture.destroy();
  }
});

it('compresses a 257-point signed path within one merge round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const pointCount = 257;
    const input = makeOrientationInput(
      Array.from({length: pointCount}, (_, row) => [row % 2 === 0 ? 1 : -1, 0, 0] as const),
      Array.from({length: pointCount}, (_, row) => (row + 1 < pointCount ? [row + 1] : [])),
      1
    );
    const expectedNormals = new Float32Array(3 * pointCount);
    for (let row = 0; row < pointCount; row++) expectedNormals[3 * row] = 1;
    const expectResult = addOrientation(
      fixture,
      'path',
      {
        normals: fixture.view('float32x3', input.normals).view,
        neighbors: {
          indices: fixture.view('uint32', input.indices).view,
          counts: fixture.view('uint32', input.counts).view,
          capacity: input.capacity
        }
      },
      1
    );
    await fixture.run();
    await expectResult(
      {
        normals: expectedNormals,
        validity: new Uint32Array(pointCount).fill(1),
        componentRows: new Uint32Array(pointCount),
        candidateOverflow: 0,
        inputIncomplete: 0
      },
      {iterationCount: 1, converged: 1}
    );
  } finally {
    fixture.destroy();
  }
});

it('certifies an empty forest and overwrites every status sentinel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeOrientationInput([], []);
    const expectResult = addOrientation(fixture, 'empty', {
      normals: fixture.view('float32x3', input.normals).view,
      neighbors: {
        indices: fixture.view('uint32', input.indices).view,
        counts: fixture.view('uint32', input.counts).view,
        capacity: input.capacity
      }
    });
    await fixture.run();
    await expectResult(orientNormalsOnCPU(input), {iterationCount: 0, converged: 1});
  } finally {
    fixture.destroy();
  }
});
