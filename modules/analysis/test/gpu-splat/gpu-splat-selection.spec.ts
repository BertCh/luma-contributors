// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatSelection,
  getGPUSplatSelectionParameterValues,
  type GPUSplatSelectionCriteria,
  type GPUSplatSelectionSettings
} from '../../src/splat-analysis/operations/gpu-splat-selection';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../spatial-test-utils';
import {
  selectZeroRadiusSphereRowsOnCPU,
  SIGNED_ZERO_SPHERE_CENTER,
  SPHERE_SELECTION_REPLAY_ROWS,
  SPHERE_SELECTION_ROWS,
  SUBNORMAL_SPHERE_CENTER
} from './gpu-splat-selection-sphere-reference';
import oracle from './gpu-splat-transform-oracle.json';
import {makeSplatTransformRotationView} from './gpu-splat-transform-test-utils';

const ORIGIN = [0, 0, 0] as const;
const IDENTITY = [1, 0, 0, 0] as const;

function makeScene(
  fixture: ReturnType<typeof makeSpatialFixture>,
  positions: readonly number[],
  columns?: Partial<Omit<typeof oracle, 'positions' | 'transform' | 'selection'>>
) {
  const rows = positions.length / 3;
  const opacities = fixture.view(
    'float32',
    new Float32Array(columns?.opacities ?? Array(rows).fill(0.5))
  );
  const mask = fixture.view('uint32', new Uint32Array(columns?.mask ?? Array(rows).fill(7)));
  const scales = new Float32Array(columns?.scales ?? Array(rows * 3).fill(0.25));
  return {
    scene: {
      positions: fixture.view('float32x3', new Float32Array(positions), 4).view,
      scales: fixture.view('float32x3', scales, 8).view,
      rotations: makeSplatTransformRotationView(
        fixture,
        columns?.rotations ?? Array.from({length: rows}).flatMap(() => IDENTITY),
        12
      ).view,
      opacities: opacities.view,
      mask: mask.view,
      semanticIds: fixture.view(
        'uint32',
        new Uint32Array(columns?.semanticIds ?? Array(rows).fill(0xfffffffe))
      ).view
    },
    opacities,
    mask
  };
}

function addSelection(
  fixture: ReturnType<typeof makeSpatialFixture>,
  scene: ReturnType<typeof makeScene>['scene'],
  id: string,
  criteria: GPUSplatSelectionCriteria,
  settings: GPUSplatSelectionSettings,
  regionMode: 'centers' | 'extent' = 'centers'
) {
  const mask = fixture.view('uint32', new Uint32Array(scene.positions.length).fill(0xffffffff), 4);
  const keptCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const parameters = fixture.view(
    'uint32',
    getGPUSplatSelectionParameterValues(criteria, settings),
    8
  );
  fixture.graph.add(
    new GPUSplatSelection({
      id,
      scene,
      criteria,
      regionMode,
      parameters: parameters.view,
      output: {
        mask: mask.view,
        status: {keptCount: keptCount.view, invalidCount: invalidCount.view}
      }
    })
  );
  return {
    update: (update: GPUSplatSelectionSettings) =>
      parameters.buffer.write(getGPUSplatSelectionParameterValues(criteria, update), 8),
    expectResult: async (expected: readonly number[], invalid: number) => {
      const [maskValues, keptCountValues, invalidValues] = await Promise.all([
        readIntegers(mask.buffer, 4),
        readIntegers(keptCount.buffer),
        readIntegers(invalidCount.buffer)
      ]);
      expect(maskValues, `${id} mask: got ${maskValues}, expected ${expected}`).toEqual(expected);
      const expectedKeptCount = expected.reduce((sum, keep) => sum + keep, 0);
      expect(
        keptCountValues,
        `${id} keptCount: got ${keptCountValues}, expected ${expectedKeptCount}`
      ).toEqual([expectedKeptCount]);
      expect(
        invalidValues,
        `${id} invalidCount: got ${invalidValues}, expected ${invalid}`
      ).toEqual([invalid]);
    }
  };
}

it('tallies a kept row after a leading hole in the fixed-layout mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, mask} = makeScene(fixture, [0, 0, 0, 1, 0, 0], {mask: [0, 7]});
    const selection = addSelection(fixture, scene, 'sparse-selection', {}, {});
    await fixture.run();
    await selection.expectResult([0, 1], 0);
    mask.buffer.write(new Uint32Array([0, 0]));
    await fixture.run();
    await selection.expectResult([0, 0], 0);
  } finally {
    fixture.destroy();
  }
});

it('selects exact represented centers at zero radius and replays the sphere parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = SPHERE_SELECTION_ROWS.flatMap<number>(row => row.position);
    const {scene, mask} = makeScene(fixture, positions, {
      mask: SPHERE_SELECTION_ROWS.map(row => row.mask),
      opacities: SPHERE_SELECTION_ROWS.map(row => row.opacity)
    });
    const criteria = {sphere: true};
    const pointSphere = {center: SIGNED_ZERO_SPHERE_CENTER, radius: -0};
    const centers = addSelection(fixture, scene, 'point-sphere', criteria, {sphere: pointSphere});
    const extent = addSelection(
      fixture,
      scene,
      'point-sphere-extent',
      criteria,
      {sphere: pointSphere, supportSigma: 2},
      'extent'
    );
    await fixture.run();
    // Only the signed-zero duplicates coincide. The two unmasked opacity-2 rows are invalid.
    const exact = selectZeroRadiusSphereRowsOnCPU(SPHERE_SELECTION_ROWS, pointSphere.center);
    await centers.expectResult(exact.mask, 2);
    // Scale 1/4 with sigma 2 gives a radius of 1/2. Y = 1.5 is on the boundary, Y = 1.75
    // lies outside, and all unmasked valid rows at Y = 1 or 1.25 are strictly inside.
    const extentMask = [1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1];
    await extent.expectResult(extentMask, 2);

    const positiveSphere = {center: SIGNED_ZERO_SPHERE_CENTER, radius: 0.25};
    centers.update({sphere: positiveSphere});
    mask.buffer.write(new Uint32Array(SPHERE_SELECTION_REPLAY_ROWS.map(row => row.mask)));
    await fixture.run();
    // At radius 1/4, Y = 1.25 is on the boundary and Y = 1.5 and 1.75 are outside.
    // Both bad rows still have opacity 2, but their new zero masks exclude them from the count.
    await centers.expectResult([1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1], 0);
    await extent.expectResult(extentMask, 0);

    // The 0x00000200 center keeps its exact match and excludes both the opposite sign
    // and the adjacent same-sign word 0x00000201.
    const displacedSphere = {center: SUBNORMAL_SPHERE_CENTER, radius: 0};
    centers.update({sphere: displacedSphere});
    await fixture.run();
    const displaced = selectZeroRadiusSphereRowsOnCPU(
      SPHERE_SELECTION_REPLAY_ROWS,
      displacedSphere.center
    );
    await centers.expectResult(displaced.mask, 0);
  } finally {
    fixture.destroy();
  }
});

it('keeps rows inside and on all six box faces and swaps off-axis rows on a quarter-turn replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions: number[] = [];
    const expected: number[] = [];
    for (let axis = 0; axis < 3; axis++) {
      for (const direction of [-1, 1]) {
        // A strict boundary comparison or missing negative face rejects the boundary or keeps exterior rows.
        for (const [magnitude, keep] of [
          [0.875, 1],
          [1, 1],
          [1.125, 0]
        ]) {
          const point = [0, 0, 0];
          point[axis] = magnitude * direction;
          positions.push(...point);
          expected.push(keep);
        }
      }
    }
    const {scene} = makeScene(fixture, positions);
    const halfSizeOne = addSelection(
      fixture,
      scene,
      'unit-box',
      {box: true},
      {
        box: {center: ORIGIN, halfSizes: [1, 1, 1], rotation: IDENTITY}
      }
    );
    const twoRows = makeScene(fixture, [1.5, 0.125, 0.25, 0.125, 1.5, 0.25]);
    const box = {center: ORIGIN, halfSizes: [2, 0.75, 1], rotation: IDENTITY} as const;
    const rotating = addSelection(fixture, twoRows.scene, 'rotating-box', {box: true}, {box});
    await fixture.run();
    await halfSizeOne.expectResult(expected, 0);
    await rotating.expectResult([1, 0], 0);
    rotating.update({box: {...box, rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2]}});
    await fixture.run();
    await rotating.expectResult([0, 1], 0);
  } finally {
    fixture.destroy();
  }
});

it('uses a bounding sphere against a box corner and replays an empty exclude list with invalid and masked rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, opacities, mask} = makeScene(fixture, [1.25, 0, 0, 1.25, 1.25, 0, 0, 0, 0]);
    const box = {center: ORIGIN, halfSizes: [1, 1, 1], rotation: IDENTITY} as const;
    const extent = addSelection(
      fixture,
      scene,
      'box-extent',
      {box: true},
      {box, supportSigma: 1},
      'extent'
    );
    const sphere = addSelection(
      fixture,
      scene,
      'sphere-extent',
      {sphere: true},
      {
        sphere: {center: ORIGIN, radius: 1},
        supportSigma: 1
      },
      'extent'
    );
    const excluded = addSelection(
      fixture,
      scene,
      'exclude',
      {classes: {mode: 'exclude', capacity: 1}},
      {}
    );
    await fixture.run();
    // The diagonal row is 0.25√2 from the unit box, so independent axis inflation would keep it in error.
    await extent.expectResult([1, 0, 1], 0);
    await sphere.expectResult([1, 0, 1], 0);
    await excluded.expectResult([1, 1, 1], 0);
    extent.update({box, supportSigma: 0});
    sphere.update({sphere: {center: ORIGIN, radius: 1}, supportSigma: 0});
    excluded.update({classIds: [0xfffffffe]});
    opacities.buffer.write(new Float32Array([0.5, 2, 0.5]));
    mask.buffer.write(new Uint32Array([7, 0, 0]));
    await fixture.run();
    await extent.expectResult([0, 0, 0], 0);
    await sphere.expectResult([0, 0, 0], 0);
    await excluded.expectResult([0, 0, 0], 0);

    excluded.update({classIds: []});
    opacities.buffer.write(new Float32Array([0.5, 0.5, 0.5]));
    await fixture.run();
    await excluded.expectResult([1, 0, 0], 0);
  } finally {
    fixture.destroy();
  }
});

it('matches the independent SciPy float64 AND predicate with exact uint32 semantic IDs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeScene(fixture, oracle.positions, oracle);
    const criteria = {
      box: true,
      sphere: true,
      opacityRange: true,
      largestScaleRange: true,
      classes: {mode: 'include', capacity: 32}
    } as const;
    const {box, sphere, opacityRange, largestScaleRange, classIds, supportSigma} =
      oracle.selection.settings;
    const settings: GPUSplatSelectionSettings = {
      box: {
        center: [box.center[0], box.center[1], box.center[2]],
        halfSizes: [box.halfSizes[0], box.halfSizes[1], box.halfSizes[2]],
        rotation: [box.rotation[0], box.rotation[1], box.rotation[2], box.rotation[3]]
      },
      sphere: {
        center: [sphere.center[0], sphere.center[1], sphere.center[2]],
        radius: sphere.radius
      },
      opacityRange: [opacityRange[0], opacityRange[1]],
      largestScaleRange: [largestScaleRange[0], largestScaleRange[1]],
      classIds,
      supportSigma
    };
    const centers = addSelection(fixture, scene, 'all-centers', criteria, settings);
    const extent = addSelection(fixture, scene, 'all-extent', criteria, settings, 'extent');
    await fixture.run();
    // Exact masks and counts; fixture rows have a nonzero margin from all float32 boundaries.
    await centers.expectResult(oracle.selection.centers, 0);
    await extent.expectResult(oracle.selection.extent, 0);
  } finally {
    fixture.destroy();
  }
});

it('keeps exact oblique contacts at a sphere and at an extent-mode box', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // The next float32 value above 6 and 7 is one step of 2^-21.
    const step = 2 ** -21;
    const sphereRows = makeScene(fixture, [2, 3, 6, 2, 3, 6 + step]);
    const sphere = addSelection(
      fixture,
      sphereRows.scene,
      'oblique-sphere-contact',
      {sphere: true},
      {
        sphere: {center: ORIGIN, radius: 7}
      }
    );
    const boxRows = makeScene(fixture, [3, 4, 7, 3, 4, 7 + step]);
    const box = addSelection(
      fixture,
      boxRows.scene,
      'oblique-box-contact',
      {box: true},
      {
        box: {center: ORIGIN, halfSizes: [1, 1, 1], rotation: IDENTITY},
        supportSigma: 28
      },
      'extent'
    );
    await fixture.run();
    // Both first rows have displacement (2, 3, 6) from the tested centre or nearest box point.
    // Its squared length is exactly 49. Squaring after a rounded reciprocal can exceed 1.
    await sphere.expectResult([1, 0], 0);
    await box.expectResult([1, 0], 0);
  } finally {
    fixture.destroy();
  }
});

it('retains overlap from support smaller than one float32 step of the sphere radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeScene(fixture, [8192, 1, 0, 8192, 3, 0], {
      scales: Array(6).fill(0.001)
    });
    const extent = addSelection(
      fixture,
      scene,
      'sub-ulp-sphere-support',
      {sphere: true},
      {
        sphere: {center: ORIGIN, radius: 8192},
        supportSigma: 0.25
      },
      'extent'
    );
    await fixture.run();
    // Adding 0.00025 to 8192 in float32 returns 8192. In squared units the support provides
    // about 4.096, which exceeds the first row's squared excess of 1 and falls short of 9.
    await extent.expectResult([1, 0], 0);
  } finally {
    fixture.destroy();
  }
});

it('keeps both exact corners of a quarter-turned box and rejects the next exterior coordinate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const nextAboveOne = 1 + 2 ** -23;
    const {scene} = makeScene(fixture, [-1, 8, 0, 1, 8, 0, -nextAboveOne, 8, 0]);
    const box = addSelection(
      fixture,
      scene,
      'quarter-turned-box-corners',
      {box: true},
      {
        box: {center: ORIGIN, halfSizes: [8, 1, 1], rotation: [1, 0, 0, 1]}
      }
    );
    await fixture.run();
    // A rounded nonzero rotation diagonal moves a corner outside. A widened boundary
    // would keep the row exactly one representable step beyond the short face.
    await box.expectResult([1, 1, 0], 0);
  } finally {
    fixture.destroy();
  }
});

it('independently enforces the upper opacity, lower scale and exact semantic-ID predicates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeScene(fixture, Array(12).fill(0), {
      opacities: [0.875, 0.5, 0.5, 0.5],
      scales: [1, 1, 1, 0.25, 0.25, 0.25, 1, 1, 1, 1, 1, 1],
      semanticIds: [0xfffffffe, 0xfffffffe, 0xffffffff, 0xfffffffe]
    });
    const criteria = {
      opacityRange: true,
      largestScaleRange: true,
      classes: {mode: 'include', capacity: 1}
    } as const;
    const selection = addSelection(fixture, scene, 'independent-selection-attributes', criteria, {
      opacityRange: [0, 0.75],
      largestScaleRange: [0.5, 2],
      classIds: [0xfffffffe]
    });
    await fixture.run();
    // Either missing bound keeps its respective row. A float32 ID comparison equates the
    // third ID to the included ID. The fourth row passes all predicates.
    await selection.expectResult([0, 0, 0, 1], 0);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], axisIndex: 2},
  {rotation: [1, 7, 5, 5], axisIndex: 0}
] as const)('keeps a row on the exact midplane of a thin box for $rotation', async ({
  rotation,
  axisIndex
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const position = [0, 0, 0];
    position[axisIndex] = 4096;
    const halfSizes: [number, number, number] = [4096, 4096, 4096];
    halfSizes[axisIndex] = 2 ** -30;
    const scales = [2, 2, 2];
    scales[axisIndex] = halfSizes[axisIndex];
    const {scene} = makeScene(fixture, position, {scales});
    const selector = addSelection(
      fixture,
      scene,
      'thin-box',
      {box: true},
      {
        box: {center: ORIGIN, halfSizes, rotation}
      }
    );
    await fixture.run();
    // In box coordinates the component on the thin axis is 4096 × (1² + 7² − 5² − 5²) / 100.
    await selector.expectResult([1], 0);
  } finally {
    fixture.destroy();
  }
});
