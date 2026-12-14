// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPUSplatClearanceCorridorParameterValues,
  GPUSplatClearanceCorridor,
  type GPUSplatClearanceCorridorProps
} from '../../../src/splat-analysis/walkable-surface/clearance-corridor/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  ellipsoid,
  type SplatEllipsoid,
  type Vector3
} from '../collision-query/splat-collision-reference';
import {
  COINCIDENT_PATH,
  endpointDistance,
  float32Vector,
  MISSING_ROW,
  OBLIQUE_PATH,
  QUARTER_METER_SETTINGS,
  RATIO_OBSTACLE,
  RATIO_SETTINGS,
  referenceCorridor,
  referenceSphere,
  ROTATED_OBSTACLE,
  SCORE_OBSTACLE,
  SCORE_SETTINGS,
  STRAIGHT_PATH,
  STRAIGHT_SCENE,
  STRAIGHT_SETTINGS,
  TURNING_PATH,
  TURNING_SCENE,
  TURNING_SETTINGS,
  UNCERTAIN_OBSTACLE
} from './splat-clearance-corridor-oracle';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const GUARD = 117;
const PATH_OFFSET = 12;
const MASK_OFFSET = 8;
const PARAMETER_OFFSET = 16;

function uploadCorridor(
  fixture: Fixture,
  id: string,
  path: readonly Vector3[],
  splats: readonly SplatEllipsoid[],
  settings: Parameters<typeof referenceCorridor>[2],
  useParameterView = true,
  useMask = true
) {
  const sectionCount = path.length - 1;
  const waypoints = fixture.view('float32x3', new Float32Array(path.flat()), PATH_OFFSET);
  const rotationWords = new Float32Array(Math.max(4, splats.length * 4));
  rotationWords.set(splats.flatMap(shape => shape.rotation));
  const rotations = fixture.view('float32', rotationWords, 16);
  const mask = useMask
    ? fixture.view('uint32', new Uint32Array(splats.map(shape => shape.mask ?? 1)), MASK_OFFSET)
    : undefined;
  const scenePositions =
    splats.length > 0
      ? fixture.view('float32x3', new Float32Array(splats.flatMap(shape => shape.position)), 4).view
      : fixture.graph.createDataView(fixture.view('float32x3', new Float32Array(3)).view.buffer, {
          format: 'float32x3',
          length: 0,
          byteOffset: 12
        });
  const scene: GPUSplatClearanceCorridorProps['scene'] = {
    positions: scenePositions,
    scales: fixture.view('float32x3', new Float32Array(splats.flatMap(shape => shape.radii)), 8)
      .view,
    rotations: fixture.graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: splats.length,
      byteOffset: 16
    }),
    opacities: fixture.view('float32', new Float32Array(splats.map(shape => shape.opacity ?? 1)), 4)
      .view,
    mask: mask?.view
  };
  const parameters = useParameterView
    ? fixture.view(
        'float32',
        getGPUSplatClearanceCorridorParameterValues(settings),
        PARAMETER_OFFSET
      )
    : undefined;

  const positions = fixture.view(
    'float32x3',
    new Float32Array(3 * (sectionCount + 1)).fill(GUARD),
    8
  );
  const radii = fixture.view('float32', new Float32Array(sectionCount + 1).fill(GUARD), 12);
  const clearance = fixture.view('float32', new Float32Array(sectionCount + 1).fill(GUARD), 16);
  const validity = fixture.view('uint32', new Uint32Array(sectionCount + 1).fill(GUARD), 20);
  const obstacles = fixture.view('uint32', new Uint32Array(sectionCount + 1).fill(GUARD), 4);
  const codes = fixture.view('uint32', new Uint32Array(sectionCount + 1).fill(GUARD), 8);
  const statuses = fixture.view('uint32', new Uint32Array(7).fill(GUARD));
  const statusWord = (word: number) =>
    fixture.graph.createDataView(statuses.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: word * 4
    });
  const rowView = <Format extends 'float32' | 'float32x3' | 'uint32'>(source: {
    view: GraphDataView<Format>;
  }) =>
    fixture.graph.createDataView(source.view.buffer, {
      format: source.view.format,
      length: sectionCount,
      byteOffset: source.view.byteOffset
    });
  fixture.graph.add(
    new GPUSplatClearanceCorridor({
      id,
      search: 'exhaustive',
      scene,
      path: waypoints.view,
      ...settings,
      parameters: parameters?.view,
      output: {
        positions: rowView(positions),
        radii: rowView(radii),
        clearance: rowView(clearance),
        validity: rowView(validity),
        obstacleIds: rowView(obstacles),
        rowStatus: rowView(codes),
        firstBlockedOrUnresolvedSection: statusWord(1),
        status: {
          count: statusWord(2),
          complete: statusWord(3),
          invalidCount: statusWord(4),
          unresolvedCount: statusWord(5)
        }
      }
    })
  );

  return {
    waypoints: waypoints.buffer,
    mask: mask?.buffer,
    parameters: parameters?.buffer,
    async expectResult(actualPath = path, actualScene = splats, actualSettings = settings) {
      const expected = referenceCorridor(actualPath, actualScene, actualSettings);
      const [centers, testedRadii, clearances, valid, obstacleIds, rowCodes, status] =
        await Promise.all([
          readFloats(positions.buffer, 8),
          readFloats(radii.buffer, 12),
          readFloats(clearance.buffer, 16),
          readIntegers(validity.buffer, 20),
          readIntegers(obstacles.buffer, 4),
          readIntegers(codes.buffer, 8),
          readIntegers(statuses.buffer)
        ]);
      expect(status).toEqual([
        GUARD,
        expected.firstStop,
        expected.count,
        expected.complete,
        expected.invalidCount,
        expected.unresolvedCount,
        GUARD
      ]);
      expect(rowCodes).toEqual([...expected.sections.map(section => section.code), GUARD]);
      expect(obstacleIds).toEqual([...expected.sections.map(section => section.obstacleId), GUARD]);
      expect(valid).toEqual([
        ...expected.sections.map((_, index) => Number(index < expected.count)),
        GUARD
      ]);
      expect(centers.slice(-3)).toEqual([GUARD, GUARD, GUARD]);
      expect(testedRadii.at(-1)).toBe(GUARD);
      expect(clearances.at(-1)).toBe(GUARD);
      for (const [index, section] of expected.sections.entries()) {
        const center: Vector3 = [
          centers[3 * index],
          centers[3 * index + 1],
          centers[3 * index + 2]
        ];
        if (index >= expected.count) {
          expect(center.every(Number.isNaN)).toBe(true);
          expect(testedRadii[index]).toBeNaN();
          expect(clearances[index]).toBeNaN();
          continue;
        }
        expect(center).toEqual(section.center);
        expect(clearances[index]).toBe(section.clearance);
        expect(Number.isFinite(testedRadii[index])).toBe(true);
        expect(
          referenceSphere(center, testedRadii[index], actualScene, actualSettings.sigmaLevel)
        ).toEqual({
          code: 1,
          obstacleId: MISSING_ROW
        });
        // The enclosing radius must cover both endpoint clearance balls, including at rounded centers.
        for (const waypoint of actualPath.slice(index, index + 2)) {
          expect(testedRadii[index]).toBeGreaterThanOrEqual(
            endpointDistance(center, float32Vector(waypoint)) + clearances[index]
          );
        }
        expect(Math.abs(testedRadii[index] - section.radius)).toBeLessThanOrEqual(
          5e-6 * Math.max(1, section.radius)
        );
      }
    }
  };
}

it('agrees with exhaustive ellipsoid checks for straight and turning corridors and rewrites the prefix on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const straight = uploadCorridor(
      fixture,
      'straight',
      STRAIGHT_PATH,
      STRAIGHT_SCENE,
      STRAIGHT_SETTINGS,
      false
    );
    const turn = uploadCorridor(fixture, 'turn', TURNING_PATH, TURNING_SCENE, TURNING_SETTINGS);
    await fixture.run();
    await straight.expectResult();
    await turn.expectResult();

    const largerSigma = {...TURNING_SETTINGS, sigmaLevel: 2};
    turn.parameters!.write(
      getGPUSplatClearanceCorridorParameterValues(largerSigma),
      PARAMETER_OFFSET
    );
    await fixture.run();
    await turn.expectResult(TURNING_PATH, TURNING_SCENE, largerSigma);

    turn.mask!.write(new Uint32Array([0, 0, 0]), MASK_OFFSET);
    const maskedScene = TURNING_SCENE.map(shape => ({...shape, mask: 0}));
    await fixture.run();
    await turn.expectResult(TURNING_PATH, maskedScene, largerSigma);

    const invalidPath: Vector3[] = [...TURNING_PATH];
    invalidPath[2] = [NaN, 2, 0];
    turn.waypoints.write(new Float32Array(invalidPath.flat()), PATH_OFFSET);
    await fixture.run();
    await turn.expectResult(invalidPath, maskedScene, largerSigma);

    const invalidSettings = {...TURNING_SETTINGS, minimumClearance: 1};
    turn.waypoints.write(new Float32Array(TURNING_PATH.flat()), PATH_OFFSET);
    turn.parameters!.write(new Float32Array([1, 1, 0.5]), PARAMETER_OFFSET);
    await fixture.run();
    await turn.expectResult(TURNING_PATH, maskedScene, invalidSettings);
  } finally {
    fixture.destroy();
  }
});

it('keeps a known blocker alongside unresolved evidence and encloses rounded or oblique sections in an empty scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const unresolvedScene = [ellipsoid([30, 10, 0], [1, 2 ** -20, 1]), TURNING_SCENE[1]];
    const unresolved = uploadCorridor(
      fixture,
      'thin',
      TURNING_PATH,
      unresolvedScene,
      TURNING_SETTINGS,
      false,
      false
    );
    const invalidScene = [{...TURNING_SCENE[0], mask: 1}, TURNING_SCENE[1]];
    const invalid = uploadCorridor(
      fixture,
      'malformed',
      TURNING_PATH,
      invalidScene,
      TURNING_SETTINGS,
      false,
      false
    );
    const boundaryPath: readonly Vector3[] = [
      [65535.99609375, 0, 0],
      [65536, 0, 0],
      [65536, 0, 0]
    ];
    const boundary = uploadCorridor(
      fixture,
      'rounded-center',
      boundaryPath,
      [],
      TURNING_SETTINGS,
      false,
      false
    );
    const oblique = uploadCorridor(
      fixture,
      'oblique',
      OBLIQUE_PATH,
      [],
      QUARTER_METER_SETTINGS,
      false,
      false
    );
    await fixture.run();
    await unresolved.expectResult();
    await invalid.expectResult();
    await boundary.expectResult();
    await oblique.expectResult();
  } finally {
    fixture.destroy();
  }
});

it('retains the last certified level near contact and reports unsupported radii and scores as unresolved', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const nearContact = uploadCorridor(
      fixture,
      'uncertain-growth',
      COINCIDENT_PATH,
      [UNCERTAIN_OBSTACLE],
      TURNING_SETTINGS
    );
    const radiusRatio = uploadCorridor(
      fixture,
      'radius-ratio',
      COINCIDENT_PATH,
      [RATIO_OBSTACLE],
      RATIO_SETTINGS
    );
    const scoreRange = uploadCorridor(
      fixture,
      'score-range',
      COINCIDENT_PATH,
      [SCORE_OBSTACLE],
      SCORE_SETTINGS
    );
    await fixture.run();
    await nearContact.expectResult();
    await radiusRatio.expectResult();
    await scoreRange.expectResult();
  } finally {
    fixture.destroy();
  }
});

it('uses the rotated long axis and preserves a resolved blocker at source row zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const corridor = uploadCorridor(
      fixture,
      'rotated-row-zero',
      COINCIDENT_PATH,
      [ROTATED_OBSTACLE],
      QUARTER_METER_SETTINGS
    );
    await fixture.run();
    await corridor.expectResult();
  } finally {
    fixture.destroy();
  }
});
