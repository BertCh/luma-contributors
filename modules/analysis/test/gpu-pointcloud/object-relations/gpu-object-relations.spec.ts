// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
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
  THIN_CONTAINMENT_BOXES
} from './object-relations-scenes';

const VIEW_OFFSET = 12;
const UNWRITTEN = 0x9a9a9a9a;

function makeRelationFixture(
  fixture: ReturnType<typeof makeSpatialFixture>,
  records: readonly RelationFixtureBox[],
  settings: GPUObjectRelationsSettings = {},
  {runtime = false, sharedPairBuffer = false}: {runtime?: boolean; sharedPairBuffer?: boolean} = {}
) {
  const objectCount = records.length;
  const pairCount = objectCount ** 2;
  const words = packRelationFixtureBoxes(records);
  const settingsValues = getGPUObjectRelationsParameterValues(settings);
  const boxes = fixture.view('uint32', words, VIEW_OFFSET);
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
