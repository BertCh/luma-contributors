// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUIslandAttachment,
  type GPUIslandAttachmentProps
} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment';
import {GPUSpatialWeightsTransform} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-transform';
import type {GPUSpatialWeights} from '../../../src/gpu-spatial-analysis/spatial-weights/spatial-weights';
import {requireTestDevice} from '../../utils/require-test-device';
import {GraphRig} from '../areal-interpolation/areal-interpolation-harness';
import {
  createIslandDistanceScene,
  getIslandDistanceReference
} from './island-attachment-distance-oracle';
import type {IslandAttachmentScene} from './island-attachment-test-utils';

const DISTANCE_GUARD = 0xa5a5a5a5;
const DISTANCE_PREFIX = 63;
const DISTANCE_SUFFIX = 3;

function createDistanceHarness(
  rig: GraphRig,
  scene: IslandAttachmentScene & {weights: Float32Array},
  capacity: number,
  options: Pick<GPUIslandAttachmentProps, 'spatialContext' | 'nearestSearch' | 'reciprocal'>
) {
  const rows = scene.offsets.length - 1;
  const positionStorage = rig.output('float32', scene.positions.length + 1);
  const positions = rig.graph.createDataView(positionStorage.view.buffer, {
    format: 'float32x2',
    length: rows,
    byteOffset: 4
  });
  const offsets = rig.output('uint32', rows + 1);
  const neighbors = rig.output('uint32', capacity);
  const weights = rig.output('float32', capacity);
  const attachment = rig.output('uint32', rows);
  const added = rig.output('uint32', capacity);
  const count = rig.output('uint32', 1);
  const requiredCount = rig.output('uint32', 1);
  const overflow = rig.output('uint32', 1);
  const uncertainCount = rig.output('uint32', 1);
  const distanceStorage = rig.output('float32', DISTANCE_PREFIX + capacity + DISTANCE_SUFFIX);
  const addedDistances = rig.graph.createDataView(distanceStorage.view.buffer, {
    format: 'float32',
    length: capacity,
    byteOffset: 4 * DISTANCE_PREFIX
  });
  distanceStorage.buffer.write(
    new Uint32Array(DISTANCE_PREFIX + capacity + DISTANCE_SUFFIX).fill(DISTANCE_GUARD)
  );
  const output = {
    offsets: offsets.view,
    neighbors: neighbors.view,
    weights: weights.view,
    attachment: attachment.view,
    added: added.view,
    addedDistances,
    status: {
      count: count.view,
      requiredCount: requiredCount.view,
      overflow: overflow.view,
      uncertainCount: uncertainCount.view
    }
  };
  const contributor = new GPUIslandAttachment({
    ...options,
    positions,
    weights: {
      offsets: rig.input(scene.offsets, 'uint32'),
      neighbors: rig.input(scene.neighbors, 'uint32'),
      weights: rig.input(scene.weights, 'float32'),
      distances: rig.input(new Float32Array(scene.neighbors.length).fill(1), 'float32')
    },
    output
  });
  positionStorage.buffer.write(scene.positions, 4);
  const readDistances = async (written: number) => {
    const distanceWords = await distanceStorage.readUint32();
    expect(distanceWords.slice(0, DISTANCE_PREFIX)).toEqual(
      Array(DISTANCE_PREFIX).fill(DISTANCE_GUARD)
    );
    expect(distanceWords.slice(DISTANCE_PREFIX + capacity)).toEqual(
      Array(DISTANCE_SUFFIX).fill(DISTANCE_GUARD)
    );
    return Array.from(
      new Float32Array(Uint32Array.from(distanceWords).buffer, 4 * DISTANCE_PREFIX, written)
    );
  };
  return {
    contributor,
    output,
    readDistances,
    replay(nextPositions: Float32Array) {
      positionStorage.buffer.write(nextPositions, 4);
      rig.resubmit();
    },
    async read() {
      const rowOffsets = await offsets.readUint32();
      const written = rowOffsets[rows];
      expect(await count.readUint32()).toEqual([written]);
      return {
        offsets: rowOffsets,
        attachment: await attachment.readUint32(),
        neighbors: (await neighbors.readUint32()).slice(0, written),
        weights: (await weights.readFloat32()).slice(0, written),
        added: (await added.readUint32()).slice(0, written),
        distances: await readDistances(written),
        requiredCount: (await requiredCount.readUint32())[0],
        overflow: (await overflow.readUint32())[0],
        uncertainCount: (await uncertainCount.readUint32())[0],
        written
      };
    }
  };
}

function expectDistances(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [slot, distance] of expected.entries()) {
    if (Number.isNaN(distance)) {
      expect(actual[slot], `distance slot ${slot}`).toBeNaN();
    } else if (distance === 0) {
      expect(actual[slot], `distance slot ${slot}`).toBe(0);
    } else {
      expect(Number.isFinite(actual[slot]), `distance slot ${slot}`).toBe(true);
      // Relative allowance for binary32 coordinate arithmetic and trigonometry.
      expect(Math.abs(actual[slot] / distance - 1), `distance slot ${slot}`).toBeLessThan(2e-5);
    }
  }
}

function expectGeographicResult(
  actual: Awaited<ReturnType<ReturnType<typeof createDistanceHarness>['read']>>,
  expected: ReturnType<typeof getIslandDistanceReference>,
  uncertainCount: number
) {
  for (const name of [
    'offsets',
    'attachment',
    'neighbors',
    'weights',
    'added',
    'requiredCount',
    'overflow'
  ] as const) {
    expect(actual[name], name).toEqual(expected[name]);
  }
  expect(actual.written).toBe(expected.neighbors.length);
  expect(actual.uncertainCount).toBe(uncertainCount);
  expectDistances(actual.distances, expected.distances);
}

const GEOGRAPHIC_CASES = [
  {nearestSearch: 'grid', reciprocal: true, capacity: 5, radius: 1},
  {nearestSearch: 'grid', reciprocal: true, capacity: 12, radius: 6371},
  {nearestSearch: 'scan', reciprocal: false, capacity: 12, radius: 6371}
] as const;

describe('GPUIslandAttachment distance evidence', () => {
  it.each(
    GEOGRAPHIC_CASES
  )('publishes spherical distances with $nearestSearch, reciprocal $reciprocal, capacity $capacity', async ({
    nearestSearch,
    reciprocal,
    capacity,
    radius
  }) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'island-geographic-distances');
    const scene = createIslandDistanceScene();
    try {
      const harness = createDistanceHarness(rig, scene, capacity, {
        nearestSearch,
        reciprocal,
        spatialContext: {
          coordinateSpace: 'longitude-latitude',
          metric: 'great-circle',
          units: 'kilometers',
          sphereRadius: radius
        }
      });
      rig.run(harness.contributor);
      const actual = await harness.read();
      const expected = getIslandDistanceReference(scene, reciprocal, capacity, radius);
      expectGeographicResult(actual, expected, 0);
      if (reciprocal) expect(actual.distances[0]).toBe(actual.distances[1]);
      if (reciprocal && capacity === 12) expect(actual.distances[4]).toBe(actual.distances[7]);

      // Both seam IDs now coincide. Old added slots become copied edges on replay.
      const replay = {...scene, positions: scene.positions.slice().fill(NaN)};
      replay.positions.set([-180, 0, 180, 0]);
      harness.replay(replay.positions);
      expectGeographicResult(
        await harness.read(),
        getIslandDistanceReference(replay, reciprocal, capacity, radius),
        0
      );

      replay.positions.set([0, 90, 180, 90]);
      harness.replay(replay.positions);
      const polar = await harness.read();
      expectGeographicResult(
        polar,
        getIslandDistanceReference(replay, reciprocal, capacity, radius),
        0
      );
      expect(polar.distances.slice(0, 2)).toEqual([0, 0]);
    } finally {
      rig.destroy();
    }
  });

  it('uses the lower mutual attachment row when the stored scores differ', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'island-mutual-distance-ownership');
    try {
      const {contributor, readDistances} = createDistanceHarness(
        rig,
        {
          positions: Float32Array.of(179, 0, -179, 0),
          offsets: Uint32Array.of(0, 0, 0),
          neighbors: Uint32Array.of(0),
          weights: Float32Array.of(0)
        },
        2,
        {
          nearestSearch: 'scan',
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle',
            sphereRadius: 1
          }
        }
      );
      recordWGSLKernelNodes(rig.graph);
      contributor.getCommandNodes(rig.graph);
      const emit = getWGSLKernelNodeRecord(
        rig.graph,
        `${contributor.id}-edges-emit-added-distances`
      );
      if (!emit) throw new Error('Expected the island distance emit kernel');
      // Run the contributor's actual emit shader, with independent CSR and winner fixtures.
      const replacements = new Map<string, GraphDataView>([
        ['attachment', rig.input(Uint32Array.of(1, 0), 'uint32')],
        ['inverseOffsets', rig.input(Uint32Array.of(0, 1, 2), 'uint32')],
        ['inverseIslands', rig.input(Uint32Array.of(1, 0), 'uint32')],
        ['outOffsets', rig.input(Uint32Array.of(0, 1, 2), 'uint32')],
        ['winningDistances', rig.input(Float32Array.of(1.25, 2.5), 'float32')]
      ]);
      rig.graph.add(
        createWGSLKernelNode(rig.graph, {
          id: 'emit-mutual-distance-fixture',
          operation: emit.operation,
          invocationCount: emit.invocationCount,
          body: emit.body,
          declarations: emit.declarations,
          bindings: emit.bindings.map(binding => ({
            ...binding,
            view: replacements.get(binding.name) ?? binding.view
          }))
        })
      );
      rig.run();
      expect(await readDistances(2)).toEqual([1.25, 1.25]);
    } finally {
      rig.destroy();
    }
  });

  it('requires complete distances to weight copied and added links downstream', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'island-copied-distance-composition');
    try {
      const scene = {
        positions: Float32Array.of(0, 0, 1, 0, 3, 0),
        offsets: Uint32Array.of(0, 1, 2, 2),
        neighbors: Uint32Array.of(1, 0),
        weights: Float32Array.of(0.25, 0.75)
      };
      const {contributor, output, read} = createDistanceHarness(rig, scene, 3, {
        nearestSearch: 'scan',
        reciprocal: false
      });
      const transformed = rig.output('float32', 3);
      const gaussian = (weights: GPUSpatialWeights) =>
        new GPUSpatialWeightsTransform({
          operation: 'kernel',
          kernel: 'gaussian',
          bandwidth: 1,
          weights,
          output: transformed.view
        });
      expect(() => gaussian(output)).toThrow(/'kernel' needs weights\.distances/);
      expect(() => gaussian(contributor.outputWeights)).toThrow(
        /'kernel' needs weights\.distances/
      );
      const completeDistances = rig.input(Float32Array.of(1, 1, 2), 'float32');
      rig.run(contributor, gaussian({...output, distances: completeDistances}));
      const actual = await read();
      expect(actual.offsets).toEqual([0, 1, 2, 3]);
      expect(actual.added).toEqual([0, 0, 1]);
      expect(actual.neighbors).toEqual([1, 0, 1]);
      expect(actual.weights).toEqual([0.25, 0.75, 1]);
      expectDistances(actual.distances, [NaN, NaN, 2]);
      const expectedGaussian = (distance: number) =>
        Math.exp(-0.5 * distance ** 2) / Math.sqrt(2 * Math.PI);
      expectDistances(await transformed.readFloat32(), [
        expectedGaussian(1),
        expectedGaussian(1),
        expectedGaussian(2)
      ]);
    } finally {
      rig.destroy();
    }
  });

  it('publishes a retained first-batch winner and then a closer later-batch winner', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'island-distance-batches');
    const rows = 8193;
    const crowdedCount = 33;
    const scene = {
      positions: new Float32Array(rows * 2).fill(NaN),
      offsets: new Uint32Array(rows + 1).fill(crowdedCount + 1),
      neighbors: new Uint32Array(crowdedCount + 2),
      weights: new Float32Array(crowdedCount + 2).fill(0.25)
    };
    scene.positions.set([179, 0, -179, 0]);
    // These non-islands fill one adjacent cell. Their 3° separation cannot win.
    for (let row = 2; row < crowdedCount + 2; row++) {
      scene.positions.set([179, 3], 2 * row);
    }
    scene.positions.set([170, 0], 2 * (rows - 1));
    for (let row = 0; row <= crowdedCount + 1; row++) {
      scene.offsets[row] = Math.max(0, row - 1);
    }
    scene.offsets[rows] = crowdedCount + 2;
    const capacity = crowdedCount + 3;
    try {
      const harness = createDistanceHarness(rig, scene, capacity, {
        nearestSearch: 'grid',
        reciprocal: false,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      });
      rig.run(harness.contributor);
      // Default metric output uses the mean Earth radius in meters.
      expectGeographicResult(
        await harness.read(),
        getIslandDistanceReference(scene, false, capacity, 6_371_008.8),
        1
      );
      const replay = {...scene, positions: scene.positions.slice()};
      replay.positions.set([179.5, 0], 2 * (rows - 1));
      harness.replay(replay.positions);
      expectGeographicResult(
        await harness.read(),
        getIslandDistanceReference(replay, false, capacity, 6_371_008.8),
        1
      );
    } finally {
      rig.destroy();
    }
  });

  it.each([
    2, 17
  ])('publishes planar grid evidence with %i equidistant candidates', async candidateCount => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'island-planar-grid-distance');
    const scene = {
      positions: new Float32Array(2 * (candidateCount + 1)),
      offsets: new Uint32Array(candidateCount + 2),
      neighbors: new Uint32Array(candidateCount),
      weights: new Float32Array(candidateCount).fill(0.5)
    };
    for (let row = 1; row <= candidateCount; row++) {
      scene.positions.set([3, 4], 2 * row);
      scene.offsets[row + 1] = row;
    }
    try {
      const harness = createDistanceHarness(rig, scene, 2, {nearestSearch: 'grid'});
      rig.run(harness.contributor);
      const actual = await harness.read();
      expect(actual.attachment[0]).toBe(1);
      expect(actual.neighbors).toEqual([1, 0]);
      expect(actual.weights).toEqual([1, 0.5]);
      expect(actual.added).toEqual([1, 0]);
      expect(actual.requiredCount).toBe(candidateCount + 1);
      expect(actual.overflow).toBe(1);
      expect(actual.uncertainCount).toBe(candidateCount === 17 ? 1 : 0);
      expectDistances(actual.distances, [5, NaN]);
    } finally {
      rig.destroy();
    }
  });

  it('scales planar lengths before squaring and marks an unrepresentable length', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'island-planar-scan-distance');
    const scene = {
      positions: Float32Array.of(0, 0, 3 * 2 ** 90, 4 * 2 ** 90),
      offsets: Uint32Array.of(0, 0, 0),
      neighbors: Uint32Array.of(0),
      weights: Float32Array.of(0)
    };
    try {
      const harness = createDistanceHarness(rig, scene, 2, {nearestSearch: 'scan'});
      rig.run(harness.contributor);
      expectDistances((await harness.read()).distances, [5 * 2 ** 90, 5 * 2 ** 90]);
      harness.replay(Float32Array.of(0, 0, 3 * 2 ** -90, 4 * 2 ** -90));
      expectDistances((await harness.read()).distances, [5 * 2 ** -90, 5 * 2 ** -90]);

      // The true distance is normal, but the ranked half-displacement can flush to zero.
      const smallestNormal = 2 ** -126;
      harness.replay(Float32Array.of(0, 0, smallestNormal, 0));
      const atLimit = await harness.read();
      expect(atLimit.attachment).toEqual([1, 0]);
      expect(atLimit.added).toEqual([1, 1]);
      expect([0, smallestNormal]).toContain(atLimit.distances[0]);
      expect(atLimit.distances[1]).toBe(atLimit.distances[0]);

      harness.replay(Float32Array.of(-3e38, 0, 3e38, 0));
      const actual = await harness.read();
      expect(actual.added).toEqual([1, 1]);
      expectDistances(actual.distances, [NaN, NaN]);
    } finally {
      rig.destroy();
    }
  });
});
