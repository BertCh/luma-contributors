// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPU_OBJECT_RELATION_FLAGS as RELATION,
  GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT,
  GPU_OBJECT_RELATIONS_MISSING_ROW,
  GPUObjectRelations,
  GPUObjectRelationsOperation,
  getGPUObjectRelationsParameterValues,
  type GPUObjectRelationsSettings
} from '../../../src/pointcloud-analysis/object-relations/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeObjectRelationsReference,
  packRelationFixtureBoxes,
  type RelationFixtureBox
} from './object-relations-reference';
import {
  CROSSING_SUPPORT_BOXES,
  DEGENERATE_SEED_BOXES,
  DIAGONALLY_SEPARATED_BOXES,
  EQUAL_ENTRY_BOXES,
  MIXED_UP_BOXES,
  MIXED_UP_CUBES,
  MIXED_UP_EDGE_BOXES,
  MIXED_UP_INTERSECTING_BOXES,
  NEARLY_ALIGNED_GRAVITY_BOXES,
  OPPOSITE_UP_BOXES,
  PARALLEL_ROTATED_STRIPS,
  POSITIVE_THRESHOLD_BOXES,
  RANKED_BOXES,
  ROUNDED_DISTANCE_TIE_BOXES,
  SEED_THRESHOLD_BOXES,
  SMALL_SEPARATED_BOXES,
  STACKED_BOXES,
  THIN_CONTAINMENT_BOXES,
  makeSeededAxisRelations,
  STRICT_VISIBILITY_BOXES,
  HALF_OVERLAP_BOXES,
  SUB_ULP_CLEARANCE_BOXES,
  NEAR_PARALLEL_SEED_BOXES
} from './object-relations-scenes';

const VIEW_OFFSET = 12;
const UNWRITTEN = 0x9a9a9a9a;

function makeRelationFixture(
  fixture: ReturnType<typeof makeSpatialFixture>,
  records: readonly RelationFixtureBox[],
  settings: GPUObjectRelationsSettings = {},
  {
    runtime = false,
    sharedPairBuffer = false,
    compact = false
  }: {runtime?: boolean; sharedPairBuffer?: boolean; compact?: boolean} = {}
) {
  const objectCount = records.length;
  const pairCount = objectCount ** 2;
  const words = packRelationFixtureBoxes(records);
  const settingsValues = getGPUObjectRelationsParameterValues(settings);
  const boxes = fixture.view('uint32', words, VIEW_OFFSET);
  const liveCount = compact
    ? fixture.view('uint32', Uint32Array.of(objectCount), VIEW_OFFSET)
    : undefined;
  const parameters = runtime ? fixture.view('float32', settingsValues, VIEW_OFFSET) : undefined;
  const inputComplete = runtime
    ? fixture.view('uint32', new Uint32Array([1]), VIEW_OFFSET)
    : undefined;
  const flagWords = fixture.view(
    'uint32',
    new Uint32Array(pairCount * (sharedPairBuffer ? 2 : 1)).fill(UNWRITTEN),
    VIEW_OFFSET
  );
  const flags = sharedPairBuffer
    ? fixture.graph.createDataView(flagWords.view.buffer, {
        format: 'uint32',
        length: pairCount,
        byteOffset: VIEW_OFFSET
      })
    : flagWords.view;
  const distance = fixture.view('float32', new Float32Array(pairCount).fill(-42), VIEW_OFFSET);
  const nearestOffset = VIEW_OFFSET + (sharedPairBuffer ? pairCount * 4 : 0);
  const nearestWords = sharedPairBuffer
    ? flagWords
    : fixture.view('uint32', new Uint32Array(pairCount).fill(UNWRITTEN), VIEW_OFFSET);
  const nearestRows = sharedPairBuffer
    ? fixture.graph.createDataView(nearestWords.view.buffer, {
        format: 'uint32',
        length: pairCount,
        byteOffset: nearestOffset
      })
    : nearestWords.view;
  const visibility = fixture.view(
    'uint32',
    new Uint32Array(objectCount).fill(UNWRITTEN),
    VIEW_OFFSET
  );
  const makeStatus = () => fixture.view('uint32', new Uint32Array([UNWRITTEN]), VIEW_OFFSET);
  const complete = makeStatus();
  const invalidCount = makeStatus();
  const unresolvedCount = makeStatus();
  fixture.graph.add(
    new GPUObjectRelations({
      ...settings,
      boxes: boxes.view,
      liveCount: liveCount?.view,
      parameters: parameters?.view,
      inputComplete: inputComplete?.view,
      output: {
        flags,
        distance: distance.view,
        nearestRows,
        visibility: visibility.view,
        status: {
          complete: complete.view,
          invalidCount: invalidCount.view,
          unresolvedCount: unresolvedCount.view
        }
      }
    })
  );
  return {
    words,
    settingsValues,
    liveCount,
    readStatus: async () =>
      Promise.all(
        [complete, invalidCount, unresolvedCount].map(
          async port => (await readIntegers(port.buffer, VIEW_OFFSET))[0]
        )
      ),
    readFlags: () => readIntegers(flagWords.buffer, VIEW_OFFSET),
    readDistance: () => readFloats(distance.buffer, VIEW_OFFSET),
    readDistanceWords: () => readIntegers(distance.buffer, VIEW_OFFSET),
    readNearest: () => readIntegers(nearestWords.buffer, nearestOffset),
    readVisibility: () => readIntegers(visibility.buffer, VIEW_OFFSET),
    boxes,
    parameters,
    inputComplete,
    async compare(expected: ReturnType<typeof computeObjectRelationsReference>) {
      const [
        actualFlags,
        actualDistance,
        actualNearest,
        actualVisibility,
        actualComplete,
        actualInvalidCount,
        actualUnresolvedCount
      ] = await Promise.all([
        readIntegers(flagWords.buffer, VIEW_OFFSET),
        readFloats(distance.buffer, VIEW_OFFSET),
        readIntegers(nearestWords.buffer, nearestOffset),
        readIntegers(visibility.buffer, VIEW_OFFSET),
        readIntegers(complete.buffer, VIEW_OFFSET),
        readIntegers(invalidCount.buffer, VIEW_OFFSET),
        readIntegers(unresolvedCount.buffer, VIEW_OFFSET)
      ]);
      expect(actualFlags.slice(0, pairCount)).toEqual([...expected.flags]);
      expect(actualNearest.slice(0, pairCount)).toEqual([...expected.nearestRows]);
      expect(actualVisibility.slice(0, objectCount)).toEqual([...expected.visibility]);
      expect(actualComplete).toEqual([expected.complete]);
      expect(actualInvalidCount).toEqual([expected.invalidCount]);
      expect(actualUnresolvedCount).toEqual([expected.unresolvedCount]);
      expected.distance.forEach((value, index) => {
        if (Number.isNaN(value)) {
          expect(actualDistance[index]).toBeNaN();
        } else {
          expect(Number.isFinite(actualDistance[index])).toBe(true);
          const tolerance = value === 0 ? 2e-5 : Math.min(2e-5, value * 1e-4);
          expect(Math.abs(actualDistance[index] - value)).toBeLessThanOrEqual(tolerance);
        }
      });
      return [actualComplete[0], actualInvalidCount[0], actualUnresolvedCount[0]];
    }
  };
}

it.each([
  {name: 'rotated and vertically separated', records: DIAGONALLY_SEPARATED_BOXES, settings: {}},
  {
    name: 'AABB overlap with disjoint tilted footprints',
    records: PARALLEL_ROTATED_STRIPS,
    settings: {}
  },
  {
    name: 'crossing footprints with no enclosed vertices',
    records: CROSSING_SUPPORT_BOXES,
    settings: {minimumSupportFraction: 0.24}
  },
  {
    name: 'contact and partial volume containment',
    records: STACKED_BOXES,
    settings: {minimumContainmentFraction: 0.75}
  },
  {name: 'stable class ties and foreground occlusion', records: RANKED_BOXES, settings: {}},
  {
    name: 'two equal first hits and complete containment',
    records: EQUAL_ENTRY_BOXES,
    settings: {minimumContainmentFraction: 1}
  },
  {
    name: 'the record yaw basis at the up-component cutoff',
    records: SEED_THRESHOLD_BOXES,
    settings: {}
  },
  {name: 'unusable row and incompatible gravity', records: MIXED_UP_BOXES, settings: {}},
  {name: 'different up vectors with axis-aligned cubes', records: MIXED_UP_CUBES, settings: {}},
  {
    name: 'different up vectors with an interior edge-edge minimum',
    records: MIXED_UP_EDGE_BOXES,
    settings: {}
  },
  {
    name: 'intersecting boxes with different up vectors',
    records: MIXED_UP_INTERSECTING_BOXES,
    settings: {}
  },
  {
    name: 'nearby up vectors within the gravity tolerance',
    records: NEARLY_ALIGNED_GRAVITY_BOXES,
    settings: {contactTolerance: 0.3}
  },
  {
    name: 'nearby up vectors outside a tighter gravity tolerance',
    records: NEARLY_ALIGNED_GRAVITY_BOXES,
    settings: {contactTolerance: 0.3, maximumUpAngleDegrees: 0.5}
  },
  {
    name: 'opposite directed up vectors',
    records: OPPOSITE_UP_BOXES,
    settings: {contactTolerance: 0.3, maximumUpAngleDegrees: 15}
  },
  {name: 'a degenerate yaw-basis seed', records: DEGENERATE_SEED_BOXES, settings: {}},
  {name: 'equal published float32 distances', records: ROUNDED_DISTANCE_TIE_BOXES, settings: {}},
  {
    name: 'nonzero vertical and camera thresholds',
    records: POSITIVE_THRESHOLD_BOXES,
    settings: {verticalGapThreshold: 0.25, directionTolerance: 0.5}
  },
  {
    name: 'thin overlap beyond the gravity extent ratio limit',
    records: THIN_CONTAINMENT_BOXES,
    settings: {minimumContainmentFraction: 0.25}
  },
  {
    name: 'a small nonzero gap and producer-minimum extents',
    records: SMALL_SEPARATED_BOXES,
    settings: {}
  },
  {
    name: 'one subject containing the viewpoint',
    records: [{center: [0, 0, 0], size: [2, 2, 2]}] as const,
    settings: {}
  },
  {name: 'empty scene', records: [], settings: {}}
])('matches float64 for $name', async ({records, settings}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeRelationFixture(fixture, records, settings);
    await fixture.run();
    await scene.compare(computeObjectRelationsReference(scene.words, scene.settingsValues));
  } finally {
    fixture.destroy();
  }
});

it('rewrites every result when parameters, box evidence and upstream completeness change on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const compatibleBoxes = MIXED_UP_CUBES.map<RelationFixtureBox>(box => ({
      ...box,
      up: [0, 1, 0]
    }));
    const scene = makeRelationFixture(
      fixture,
      compatibleBoxes,
      {},
      {runtime: true, sharedPairBuffer: true}
    );
    const parameters = scene.parameters!.buffer;
    const certificate = scene.inputComplete!.buffer;
    const runFrame = async (words: Uint32Array, settings: Float32Array, inputComplete = true) => {
      scene.boxes.buffer.write(words, VIEW_OFFSET);
      parameters.write(settings, VIEW_OFFSET);
      certificate.write(new Uint32Array([Number(inputComplete)]), VIEW_OFFSET);
      await fixture.run();
      return scene.compare(computeObjectRelationsReference(words, settings, inputComplete));
    };
    await fixture.run();
    expect(
      await scene.compare(computeObjectRelationsReference(scene.words, scene.settingsValues))
    ).toEqual([1, 0, 0]);

    const changedSettings = getGPUObjectRelationsParameterValues({
      cameraRight: [0, 0, 1],
      cameraForward: [1, 0, 0],
      viewpoint: [0, 0, 11],
      visibilityTolerance: 0.125
    });
    const partial = packRelationFixtureBoxes([
      {...compatibleBoxes[0], status: 1},
      compatibleBoxes[1]
    ]);
    expect(await runFrame(partial, changedSettings)).toEqual([0, 0, 0]);
    expect(await runFrame(scene.words, changedSettings)).toEqual([1, 0, 0]);
    const flagged = packRelationFixtureBoxes([
      {...compatibleBoxes[0], flags: 8},
      compatibleBoxes[1]
    ]);
    expect(await runFrame(flagged, changedSettings)).toEqual([0, 0, 0]);
    expect(await runFrame(scene.words, changedSettings)).toEqual([1, 0, 0]);
    expect(await runFrame(packRelationFixtureBoxes(MIXED_UP_CUBES), changedSettings)).toEqual([
      0, 0, 2
    ]);
    expect(await runFrame(scene.words, changedSettings)).toEqual([1, 0, 0]);
    const invalid = packRelationFixtureBoxes([
      {...compatibleBoxes[0], center: [NaN, 0, 6]},
      compatibleBoxes[1]
    ]);
    expect(await runFrame(invalid, changedSettings)).toEqual([0, 1, 0]);
    expect(await runFrame(scene.words, changedSettings, false)).toEqual([0, 0, 0]);

    const invalidSettings = changedSettings.slice();
    invalidSettings[10] = NaN;
    expect(await runFrame(scene.words, invalidSettings)).toEqual([0, 0, 0]);
    expect(await runFrame(scene.words, changedSettings)).toEqual([1, 0, 0]);
    const nearlyAligned = packRelationFixtureBoxes(NEARLY_ALIGNED_GRAVITY_BOXES);
    expect(
      await runFrame(
        nearlyAligned,
        getGPUObjectRelationsParameterValues({maximumUpAngleDegrees: 0.5})
      )
    ).toEqual([0, 0, 2]);
    expect(
      await runFrame(
        nearlyAligned,
        getGPUObjectRelationsParameterValues({maximumUpAngleDegrees: 1})
      )
    ).toEqual([1, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('resolves named operation inputs and publishes all geometry, ranking and status ports', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const boxes = packRelationFixtureBoxes(MIXED_UP_CUBES);
  const parameters = getGPUObjectRelationsParameterValues({directionTolerance: 3});
  const operation = new GPUObjectRelationsOperation({
    objectCount: 2,
    boxes: 'scene-boxes',
    liveCount: 'live-count',
    parameters: 'camera-settings',
    inputComplete: 'scene-complete',
    output: {
      flags: 'relations',
      distance: 'meters',
      nearestRows: 'neighbors',
      visibility: 'visible',
      status: {complete: 'complete', invalidCount: 'invalid', unresolvedCount: 'unresolved'}
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      'scene-boxes': {format: 'uint32', values: boxes},
      'live-count': {format: 'uint32', values: Uint32Array.of(2)},
      'camera-settings': {format: 'float32', values: parameters},
      'scene-complete': {format: 'uint32', values: new Uint32Array([1])}
    },
    operations: [operation],
    outputs: ['relations', 'meters', 'neighbors', 'visible', 'complete', 'invalid', 'unresolved']
  });
  const expected = computeObjectRelationsReference(boxes, parameters);
  expect(result).toMatchObject({
    relations: expected.flags,
    meters: new Float32Array([NaN, 2, 2, NaN]),
    neighbors: expected.nearestRows,
    visible: expected.visibility,
    complete: new Uint32Array([0]),
    invalid: new Uint32Array([0]),
    unresolved: new Uint32Array([2])
  });
});

it('meets the inclusive half-footprint and half-height thresholds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeRelationFixture(fixture, HALF_OVERLAP_BOXES, {
      minimumContainmentFraction: 0.5
    });
    await fixture.run();
    const flags = await scene.readFlags();
    // The support face passes through the subject center along X and Y, respectively.
    expect(flags[3] & RELATION.on).toBe(RELATION.on);
    expect(flags[6] & RELATION.inside).toBe(RELATION.inside);
  } finally {
    fixture.destroy();
  }
});

it('keeps an exactly one-metre first-face lead visible and replays a smaller cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeRelationFixture(fixture, STRICT_VISIBILITY_BOXES, {}, {runtime: true});
    for (const [tolerance, expected] of [
      [1, [1, 1]],
      [0.999, [0, 1]],
      [1, [1, 1]]
    ] as const) {
      scene.parameters!.buffer.write(
        getGPUObjectRelationsParameterValues({
          visibilityTolerance: tolerance
        }),
        VIEW_OFFSET
      );
      await fixture.run();
      expect(await scene.readVisibility()).toEqual(expected);
    }
  } finally {
    fixture.destroy();
  }
});

it('distinguishes contact from sub-ulp center separation when ranking the same class', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeRelationFixture(fixture, SUB_ULP_CLEARANCE_BOXES);
    await fixture.run();
    const distance = await scene.readDistance();
    expect(distance.slice(1, 3)).toEqual([2 ** -23, 0]);
    expect((await scene.readNearest()).slice(0, 2)).toEqual([2, 1]);
    const flags = await scene.readFlags();
    expect(flags[1] & RELATION.nearestOfClass).toBe(0);
    expect(flags[2] & RELATION.nearestOfClass).toBe(RELATION.nearestOfClass);
  } finally {
    fixture.destroy();
  }
});

it('resolves a nearly parallel yaw seed and rejects the parallel control', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeRelationFixture(fixture, NEAR_PARALLEL_SEED_BOXES);
    await fixture.run();
    const distance = await scene.readDistance();
    const slope = 2 ** -12;
    const expected = (32 * slope) / Math.hypot(1, slope) - 2 ** -8;
    // The direction and projection cost fewer than 16 float32 roundings on terms at most 2^-6.
    expect(Math.abs(distance[1] - expected)).toBeLessThan(16 * 2 ** -24 * 2 ** -6);
    expect(distance[2]).toBeNaN();
    expect(await scene.readVisibility()).toEqual([1, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('ranks 24 seeded asymmetric boxes by their closed-form interval separation at full capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {boxes, clearance, order} = makeSeededAxisRelations();
  const capacity = GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT;
  const lastBox = boxes[boxes.length - 1];
  const padding: RelationFixtureBox[] = Array.from({length: capacity - boxes.length}, () => ({
    center: [NaN, 0, 1],
    size: [2, 2, 2]
  }));
  try {
    const scene = makeRelationFixture(
      fixture,
      [...boxes.slice(0, -1), ...padding, lastBox],
      {},
      {compact: true}
    );
    await fixture.run();
    const distance = await scene.readDistance();
    expect(distance[0]).toBeNaN();
    clearance.forEach((value, row) => {
      // The coordinates are dyadic, and squared deltas fit in 24 mantissa bits.
      // Allow four unit roundoffs for the square root and possible fused dot.
      const index = row + 1 === boxes.length - 1 ? capacity - 1 : row + 1;
      expect(Math.abs(distance[index] - value)).toBeLessThanOrEqual(
        4 * 2 ** -24 * Math.max(1, value)
      );
    });
    const nearest = await scene.readNearest();
    expect(nearest.slice(0, order.length)).toEqual(
      order.map(row => (row === boxes.length - 1 ? capacity - 1 : row))
    );
    expect(nearest.slice(order.length, capacity)).toEqual(
      new Array(capacity - order.length).fill(GPU_OBJECT_RELATIONS_MISSING_ROW)
    );
    expect(await scene.readStatus()).toEqual([0, padding.length, 0]);
    for (const [liveCount, complete] of [
      [0, 1],
      [capacity + 1, 0]
    ]) {
      scene.liveCount!.buffer.write(Uint32Array.of(liveCount), VIEW_OFFSET);
      await fixture.run();
      expect(await scene.readStatus()).toEqual([complete, 0, 0]);
      expect((await scene.readFlags()).every(value => value === 0)).toBe(true);
      expect((await scene.readVisibility()).every(value => value === 0)).toBe(true);
      expect((await scene.readDistance()).every(Number.isNaN)).toBe(true);
      expect(
        (await scene.readNearest()).every(value => value === GPU_OBJECT_RELATIONS_MISSING_ROW)
      ).toBe(true);
    }
    scene.liveCount!.buffer.write(Uint32Array.of(capacity), VIEW_OFFSET);
    await fixture.run();
    expect(await scene.readStatus()).toEqual([0, padding.length, 0]);
    expect(await scene.readDistance()).toEqual(distance);
    expect(await scene.readNearest()).toEqual(nearest);
  } finally {
    fixture.destroy();
  }
});

it('lowers the seeded relation table as a named operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {boxes, clearance, order} = makeSeededAxisRelations();
  const packed = packRelationFixtureBoxes(boxes);
  const operation = new GPUObjectRelationsOperation({
    objectCount: boxes.length,
    boxes: 'records',
    liveCount: 'live',
    output: {
      flags: 'flags',
      distance: 'distance',
      nearestRows: 'neighbors',
      visibility: 'visibility',
      status: {complete: 'complete', invalidCount: 'invalid', unresolvedCount: 'unresolved'}
    }
  });
  const maximum = await runOperationGraph(device, {
    inputs: {
      records: {format: 'uint32', values: packed},
      live: {format: 'uint32', values: Uint32Array.of(boxes.length)}
    },
    operations: [operation],
    outputs: ['flags', 'distance', 'neighbors', 'visibility', 'complete', 'invalid', 'unresolved']
  });
  expect(maximum).toMatchObject({
    complete: Uint32Array.of(1),
    invalid: Uint32Array.of(0),
    unresolved: Uint32Array.of(0)
  });
  expect([...maximum['neighbors'].slice(0, order.length)]).toEqual(order);
  clearance.forEach((value, row) => {
    // Exact dyadic separations before the squared norm, with four float32 unit roundoffs.
    expect(Math.abs(maximum['distance'][row + 1] - value)).toBeLessThanOrEqual(
      4 * 2 ** -24 * Math.max(1, value)
    );
  });
});

it('compares the exact lead between equally rounded front faces to adjacent cutoffs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const records = (depth: number): RelationFixtureBox[] => [
    {center: [0, 0, depth], size: [2, 2, 1.2]},
    {center: [0, 0, depth - 1], size: [2, 2, 1.2]}
  ];
  try {
    const scene = makeRelationFixture(fixture, records(2), {}, {runtime: true});
    for (const depth of [2, 3, 4]) {
      scene.boxes.buffer.write(packRelationFixtureBoxes(records(depth)), VIEW_OFFSET);
      for (const [tolerance, visible] of [
        [1, 1],
        [1 - 2 ** -24, 0]
      ]) {
        scene.parameters!.buffer.write(
          getGPUObjectRelationsParameterValues({visibilityTolerance: tolerance}),
          VIEW_OFFSET
        );
        await fixture.run();
        // The packed half extent cancels in the difference of the two front faces.
        expect(await scene.readVisibility()).toEqual([visible, 1]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('sets the half-support bit only at or above exact bisection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeRelationFixture(fixture, HALF_OVERLAP_BOXES);
    for (const [offset, expected] of [
      [-(2 ** -25), 0],
      [0, RELATION.on],
      [2 ** -25, RELATION.on]
    ]) {
      const records = [
        {...HALF_OVERLAP_BOXES[0], center: [offset, 0, 8] as const},
        ...HALF_OVERLAP_BOXES.slice(1)
      ];
      scene.boxes.buffer.write(packRelationFixtureBoxes(records), VIEW_OFFSET);
      await fixture.run();
      expect((await scene.readFlags())[3] & RELATION.on).toBe(expected);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the same sub-ulp vertical gap for distance, ranking and gravity at two yaws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const records = (yaw: number): RelationFixtureBox[] =>
    [-1, 1 + 2 ** -23, -3].map((height, index) => ({
      center: [0, height, 5],
      size: [2, 2, 2],
      yaw,
      classId: index ? 4 : 9
    }));
  try {
    const scene = makeRelationFixture(fixture, records(0), {contactTolerance: 0});
    for (const yaw of [0, 0.25]) {
      scene.boxes.buffer.write(packRelationFixtureBoxes(records(yaw)), VIEW_OFFSET);
      await fixture.run();
      expect((await scene.readDistance()).slice(1, 3)).toEqual([2 ** -23, 0]);
      expect((await scene.readNearest()).slice(0, 2)).toEqual([2, 1]);
      const flags = await scene.readFlags();
      expect(flags[1] & (RELATION.above | RELATION.on | RELATION.nearestOfClass)).toBe(
        RELATION.above
      );
      expect(flags[2] & RELATION.nearestOfClass).toBe(RELATION.nearestOfClass);
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps the input-row tie break for exact one-metre horizontal and vertical clearances', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const records = (
    subjectHeight: number,
    referenceHeight: number,
    referenceY: number
  ): RelationFixtureBox[] => [
    {center: [0, 0.3, 8], size: [2, subjectHeight, 2]},
    {center: [3, 0.3, 8], size: [2, subjectHeight, 2], classId: 9},
    {center: [0, referenceY, 8], size: [2, referenceHeight, 2], classId: 9}
  ];
  try {
    const scene = makeRelationFixture(fixture, records(0.7, 0.7, 2));
    for (const [subjectHeight, referenceHeight, referenceY] of [
      [0.7, 0.7, 2],
      [0.5, 0.9, 2],
      [0.6, 1.2, 2.2]
    ]) {
      scene.boxes.buffer.write(
        packRelationFixtureBoxes(records(subjectHeight, referenceHeight, referenceY)),
        VIEW_OFFSET
      );
      await fixture.run();
      // Both exact packed-input face separations are one metre.
      expect((await scene.readDistanceWords()).slice(1, 3)).toEqual([0x3f800000, 0x3f800000]);
      expect((await scene.readNearest()).slice(0, 2)).toEqual([1, 2]);
      const flags = await scene.readFlags();
      expect(flags[1] & RELATION.nearestOfClass).toBe(RELATION.nearestOfClass);
      expect(flags[2] & RELATION.nearestOfClass).toBe(0);
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes completeness for an occupied-only fit and rejects a nonzero count at zero capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const singleton = makeSpatialFixture(device);
  const emptyTable = makeSpatialFixture(device);
  try {
    const occupied = makeRelationFixture(singleton, [
      {center: [0, 0, 8], size: [2, 2, 2], flags: 4096}
    ]);
    const empty = makeRelationFixture(emptyTable, [], {}, {compact: true, runtime: true});
    await singleton.run();
    expect(await occupied.readVisibility()).toEqual([1]);
    expect(await occupied.readStatus()).toEqual([1, 0, 0]);
    await emptyTable.run();
    expect(await empty.readStatus()).toEqual([1, 0, 0]);
    empty.liveCount!.buffer.write(Uint32Array.of(1), VIEW_OFFSET);
    await emptyTable.run();
    expect(await empty.readStatus()).toEqual([0, 0, 0]);
  } finally {
    singleton.destroy();
    emptyTable.destroy();
  }
});
