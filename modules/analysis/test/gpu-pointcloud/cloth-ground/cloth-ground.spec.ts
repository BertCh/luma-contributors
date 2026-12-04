// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUPointCloudClothGroundParameterValues,
  GPUPointCloudClothGround,
  GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH
} from '../../../src/pointcloud-analysis/cloth-ground/index';
import {getGPUPointCloudGridParameterValues} from '../../../src/pointcloud-analysis/operations/pointcloud-grid-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  CLOTH_TEST_SETTINGS,
  DATUM_CLOTH_SETTINGS,
  FLAT_CLOTH,
  FLOAT32_EDGE_CLOTH,
  GAP_CLOTH,
  LOWER_FACE_CLOTH,
  makeDatumCloth,
  OVERFLOWING_OFFSET_CLOTH,
  ROOF_CLOTH,
  simulateClothReference,
  SLOPE_CLOTH,
  STOPPING_CLOTH,
  STOPPING_CLOTH_SETTINGS,
  UNEQUAL_CLOTH_SETTINGS,
  type ClothScene
} from './cloth-ground-reference';

function makeClothOutputs(
  fixture: ReturnType<typeof makeSpatialFixture>,
  cellCount: number,
  pointCount: number
) {
  const surface = fixture.view('float32', new Float32Array(cellCount).fill(NaN), 4);
  const groundMask = fixture.view('uint32', new Uint32Array(pointCount).fill(37), 4);
  const validity = fixture.view('uint32', new Uint32Array(pointCount).fill(37), 4);
  const word = () => fixture.view('uint32', Uint32Array.of(37), 4);
  const status = {
    iterationCount: word(),
    converged: word(),
    iterationLimitReached: word(),
    complete: word(),
    approximation: word()
  };
  return {
    output: {
      groundSurface: surface.view,
      groundMask: groundMask.view,
      validity: validity.view,
      status: {
        iterationCount: status.iterationCount.view,
        converged: status.converged.view,
        iterationLimitReached: status.iterationLimitReached.view,
        complete: status.complete.view,
        approximation: status.approximation.view
      }
    },
    async expectResults(expected: ReturnType<typeof simulateClothReference>) {
      const heights = await readFloats(surface.buffer, 4);
      expect(heights).toHaveLength(cellCount);
      for (const [cell, height] of heights.entries()) {
        // The fixture elevations and spring updates are dyadic. Allow absolute float32 error
        // of 1e-6 here while checking integer labels and stopping status exactly.
        expect(
          Math.abs(height - expected.groundSurface[cell]),
          `cloth cell ${cell}`
        ).toBeLessThanOrEqual(1e-6);
      }
      if (pointCount > 0) {
        expect(await readIntegers(groundMask.buffer, 4)).toEqual(expected.groundMask);
        expect(await readIntegers(validity.buffer, 4)).toEqual(expected.validity);
      }
      for (const [name, result] of Object.entries(status)) {
        expect(await readIntegers(result.buffer, 4), name).toEqual([
          expected.status[name as keyof typeof status]
        ]);
      }
    }
  };
}

const LATER_WORKGROUP_CLOTH: ClothScene = {
  grid: {origin: [0, 0], cellSize: 1, width: 257, height: 1},
  // Only the second reduction workgroup sees motion. Its lone cell is adjacent to pinned ground.
  points: Array.from({length: 257}, (_, column) => [column, 0, column === 256 ? 8 : 0] as const),
  maximumIterations: 2
};

const SCENES: {name: string; scene: ClothScene; settings?: typeof CLOTH_TEST_SETTINGS}[] = [
  {name: 'flat cells with mixed returns, excluded rows and an exact threshold', scene: FLAT_CLOTH},
  {name: 'a roof with no ground returns directly below it', scene: ROOF_CLOTH},
  {
    name: 'a southward slope with odd executed-sweep parity',
    scene: {...SLOPE_CLOTH, maximumIterations: 3}
  },
  {
    name: 'the slope laid out northward',
    scene: {...SLOPE_CLOTH, grid: {...SLOPE_CLOTH.grid, rowDirection: 'north'}}
  },
  {name: 'an empty cell between grounded masses on budget exit', scene: GAP_CLOTH},
  {name: 'a zero sweep budget', scene: {...SLOPE_CLOTH, maximumIterations: 0}},
  {name: 'an empty position view at the backing buffer end', scene: {...SLOPE_CLOTH, points: []}},
  {name: 'motion restricted to the second reduction workgroup', scene: LATER_WORKGROUP_CLOTH},
  {name: 'unequal gravity and stiffness', scene: GAP_CLOTH, settings: UNEQUAL_CLOTH_SETTINGS},
  {
    name: 'stopping at exactly the tolerance',
    scene: STOPPING_CLOTH,
    settings: STOPPING_CLOTH_SETTINGS
  },
  {
    name: 'small gravity steps in a local datum',
    scene: makeDatumCloth(0),
    settings: DATUM_CLOTH_SETTINGS
  },
  {
    name: 'the same steps in a datum shifted by 1000',
    scene: makeDatumCloth(1000),
    settings: DATUM_CLOTH_SETTINGS
  },
  {
    name: 'classification before rounding the datum-restored surface',
    scene: makeDatumCloth(1000, 1),
    settings: {...DATUM_CLOTH_SETTINGS, gravityStep: 3 * 2 ** -16}
  },
  {name: 'an uploaded point rounded onto the upper grid edge', scene: FLOAT32_EDGE_CLOTH},
  {
    name: 'points below the lower XY faces with northward rows',
    scene: {...LOWER_FACE_CLOTH, grid: {...LOWER_FACE_CLOTH.grid, rowDirection: 'north'}}
  },
  {
    name: 'points below the lower XY faces with southward rows',
    scene: {...LOWER_FACE_CLOTH, grid: {...LOWER_FACE_CLOTH.grid, rowDirection: 'south'}}
  },
  {name: 'an overflowing local XY offset', scene: OVERFLOWING_OFFSET_CLOTH}
];

it.each(SCENES)('matches the independent cloth oracle on $name', async ({scene, settings}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const clothSettings =
      settings ??
      (scene === FLAT_CLOTH ? CLOTH_TEST_SETTINGS : {...CLOTH_TEST_SETTINGS, threshold: 0.125});
    const pointCount = scene.points.length;
    const uploaded = pointCount ? Float32Array.from(scene.points.flat()) : new Float32Array(3);
    const positionView = fixture.view('float32x3', uploaded, pointCount ? 12 : 0).view;
    const positions = pointCount
      ? positionView
      : fixture.graph.createDataView(positionView.buffer, {
          format: 'float32x3',
          byteOffset: uploaded.byteLength,
          length: 0
        });
    const mask = scene.mask
      ? fixture.view('uint32', Uint32Array.from(scene.mask), 4).view
      : undefined;
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudClothGroundParameterValues(clothSettings),
      4
    );
    const gridParameters = fixture.view(
      'float32',
      getGPUPointCloudGridParameterValues(scene.grid),
      4
    );
    const result = makeClothOutputs(fixture, scene.grid.width * scene.grid.height, pointCount);
    fixture.graph.add(
      new GPUPointCloudClothGround({
        grid: scene.grid,
        gridParameters: gridParameters.view,
        maximumIterations: scene.maximumIterations,
        positions,
        mask,
        parameters: parameters.view,
        output: result.output
      })
    );
    await fixture.run();
    await result.expectResults(simulateClothReference(scene, clothSettings));
  } finally {
    fixture.destroy();
  }
});

it('replays settings and masks, clearing obsolete minima, surface, labels and status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  try {
    const scene = FLAT_CLOTH;
    const originalMask = Uint32Array.from(scene.mask!);
    const positions = fixture.view('float32x3', Float32Array.from(scene.points.flat()));
    const mask = fixture.view('uint32', originalMask);
    const gridParameters = fixture.view('float32', getGPUPointCloudGridParameterValues(scene.grid));
    parameters = new GPUParameterBuffer(device, {
      id: 'cloth-settings',
      format: 'float32',
      length: GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH,
      values: getGPUPointCloudClothGroundParameterValues(CLOTH_TEST_SETTINGS)
    });
    const result = makeClothOutputs(
      fixture,
      scene.grid.width * scene.grid.height,
      scene.points.length
    );
    fixture.graph.add(
      new GPUPointCloudClothGround({
        grid: scene.grid,
        gridParameters: gridParameters.view,
        maximumIterations: scene.maximumIterations,
        positions: positions.view,
        mask: mask.view,
        parameters: parameters.importToGraph(fixture.graph),
        output: result.output
      })
    );
    await fixture.run();
    await result.expectResults(simulateClothReference(scene));

    const noPoints = originalMask.map(() => 0);
    mask.buffer.write(noPoints);
    await fixture.run();
    const empty = simulateClothReference({...scene, mask: Array.from(noPoints)});
    await result.expectResults(empty);

    mask.buffer.write(originalMask);
    const invalidSettings = getGPUPointCloudClothGroundParameterValues(CLOTH_TEST_SETTINGS);
    invalidSettings[0] = NaN;
    parameters.write(invalidSettings);
    await fixture.run();
    await result.expectResults({...empty, status: {...empty.status, complete: 0, converged: 0}});

    // Restore support after both disarmed submissions. A stricter threshold changes the first label.
    const stricter = {...CLOTH_TEST_SETTINGS, threshold: 0.25};
    parameters.write(getGPUPointCloudClothGroundParameterValues(stricter));
    await fixture.run();
    await result.expectResults(simulateClothReference(scene, stricter));
  } finally {
    fixture.destroy();
    parameters?.destroy();
  }
});

it('replays the grid origin and cell size on one compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene: ClothScene = {
      grid: {origin: [0, 0], width: 1, height: 1, cellSize: 1},
      points: [
        [0.75, 0, 2],
        [1.5, 0, 4]
      ],
      maximumIterations: 5
    };
    const positions = fixture.view('float32x3', Float32Array.from(scene.points.flat()));
    const gridParameters = fixture.view('float32', getGPUPointCloudGridParameterValues(scene.grid));
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudClothGroundParameterValues(CLOTH_TEST_SETTINGS)
    );
    const result = makeClothOutputs(fixture, 1, 2);
    fixture.graph.add(
      new GPUPointCloudClothGround({
        grid: scene.grid,
        gridParameters: gridParameters.view,
        positions: positions.view,
        parameters: parameters.view,
        maximumIterations: scene.maximumIterations,
        output: result.output
      })
    );

    await fixture.run();
    const initial = simulateClothReference(scene);
    expect(initial.validity).toEqual([1, 0]);
    await result.expectResults(initial);

    const shifted = {...scene.grid, origin: [1, 0] as const};
    gridParameters.buffer.write(getGPUPointCloudGridParameterValues(shifted));
    await fixture.run();
    const translated = simulateClothReference({...scene, grid: shifted});
    expect(translated.validity).toEqual([0, 1]);
    await result.expectResults(translated);

    const resized = {...shifted, cellSize: 0.25};
    gridParameters.buffer.write(getGPUPointCloudGridParameterValues(resized));
    await fixture.run();
    const empty = simulateClothReference({...scene, grid: resized});
    expect(empty.validity).toEqual([0, 0]);
    await result.expectResults(empty);

    const invalidGrid = getGPUPointCloudGridParameterValues(resized);
    invalidGrid[3] = 0;
    gridParameters.buffer.write(invalidGrid);
    await fixture.run();
    await result.expectResults({...empty, status: {...empty.status, complete: 0, converged: 0}});
  } finally {
    fixture.destroy();
  }
});
