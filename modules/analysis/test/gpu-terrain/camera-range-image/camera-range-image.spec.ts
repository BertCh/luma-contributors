// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTerrainCameraRangeImageParameterValues,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH,
  type GPUTerrainCameraRangeImageSettings
} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';
import {GPUTerrainCameraRangeImage} from '../../../src/gpu-terrain/camera-range-image/gpu-terrain-camera-range-image';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeTerrainCameraRangeImageOnCPU,
  type CameraRangeImageScene
} from './camera-range-image-oracle';
import {
  aboveNonDyadicTangent,
  belowNonDyadicTangent,
  blockBeyondCap,
  blockWithHoles,
  cappedBlock,
  cone,
  curvedPlane,
  decimalNoDataPlane,
  fullyRefractedPlane,
  insideTerrain,
  invalidBlock,
  maskedBlock,
  nearTangentMiss,
  noDataBlock,
  nonDyadicTangent,
  obliqueBeyondGroundCap,
  obliqueGroundCap,
  saddle,
  singleBlock,
  stridedFlat,
  TANGENT_HEIGHT_INCREMENT,
  tangentSaddle,
  tiltedPlane,
  upward,
  verticalPlane,
  westboundBlock,
  widePlaneMaskedCell,
  widePlaneValidCell
} from './camera-range-image-scenes';

const FLOAT_BANDS = ['range', 'zDepth', 'hitEast', 'hitNorth', 'hitUp'] as const;
const STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'unresolvedCount'
] as const;

async function withRangeImage(
  device: Device,
  scene: CameraRangeImageScene,
  maximumIterations: number | undefined,
  check: (
    render: (settings?: GPUTerrainCameraRangeImageSettings) => Promise<RangeImageReadback>
  ) => Promise<void>,
  storageKind: 'buffer' | 'texture' = 'buffer'
) {
  const graph = new GPUCommandGraph(device);
  const outputs = new Array<Buffer>();
  const pixelCount =
    Math.floor(scene.imageWidth / (scene.stride ?? 1)) *
    Math.floor(scene.imageHeight / (scene.stride ?? 1));
  const elevation =
    storageKind === 'texture'
      ? device.createTexture({
          format: 'r32float',
          width: scene.grid.width,
          height: scene.grid.height,
          usage: Texture.SAMPLE | Texture.COPY_DST
        })
      : createInputBuffer(device, scene.values);
  const validity = scene.validity ? createInputBuffer(device, scene.validity) : undefined;
  const parameters = new GPUParameterBuffer(device, {
    id: 'camera-range-image-settings',
    format: 'float32',
    length: GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH,
    values: getGPUTerrainCameraRangeImageParameterValues(scene.settings, scene.grid)
  });

  const makeOutput = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    outputs.push(buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  try {
    const bandMetadata = {
      id: 'terrain',
      format: 'float32' as const,
      validity:
        validity && importGraphBuffer(graph, 'validity', validity, 'uint32', scene.values.length),
      scale: scene.scale,
      offset: scene.offset,
      noDataValue: scene.noDataValue
    };
    let terrain: GPURasterBand<'float32'>;
    if (elevation instanceof Texture) {
      elevation.writeData(scene.values);
      const handle = graph.importTexture(
        {
          id: 'terrain-texture',
          format: 'r32float',
          width: scene.grid.width,
          height: scene.grid.height,
          usage: elevation.props.usage
        },
        elevation
      );
      terrain = {
        ...bandMetadata,
        storage: {kind: 'texture', view: graph.createTextureView(handle, {mipLevelCount: 1})}
      };
    } else {
      terrain = {
        ...bandMetadata,
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'terrain', elevation, 'float32', scene.values.length)
        }
      };
    }
    const output = {
      range: makeOutput('range', 'float32', pixelCount),
      zDepth: makeOutput('zDepth', 'float32', pixelCount),
      hitEast: makeOutput('hitEast', 'float32', pixelCount),
      hitNorth: makeOutput('hitNorth', 'float32', pixelCount),
      hitUp: makeOutput('hitUp', 'float32', pixelCount),
      sky: makeOutput('sky', 'uint32', pixelCount),
      status: {
        complete: makeOutput('complete', 'uint32', 1),
        converged: makeOutput('converged', 'uint32', 1),
        iterationCount: makeOutput('iterationCount', 'uint32', 1),
        iterationLimitReached: makeOutput('iterationLimitReached', 'uint32', 1),
        unresolvedCount: makeOutput('unresolvedCount', 'uint32', 1)
      }
    };
    const contributor = new GPUTerrainCameraRangeImage(graph, {
      grid: scene.grid,
      elevation: terrain,
      imageWidth: scene.imageWidth,
      imageHeight: scene.imageHeight,
      stride: scene.stride,
      maximumIterations,
      parameters: parameters.importToGraph(graph),
      output
    });
    graph.add(contributor);
    const compiled = graph.compile();
    try {
      await check(async (settings = scene.settings) => {
        parameters.write(getGPUTerrainCameraRangeImageParameterValues(settings, scene.grid));
        submitGraph(device, compiled);
        const [[range, zDepth, hitEast, hitNorth, hitUp], sky, statuses] = await Promise.all([
          Promise.all(outputs.slice(0, FLOAT_BANDS.length).map(buffer => readFloat32(buffer))),
          readUint32(outputs[FLOAT_BANDS.length]),
          Promise.all(outputs.slice(FLOAT_BANDS.length + 1).map(buffer => readUint32(buffer)))
        ]);
        const [complete, converged, iterationCount, iterationLimitReached, unresolvedCount] =
          statuses.map(([value]) => value);
        return {
          range,
          zDepth,
          hitEast,
          hitNorth,
          hitUp,
          sky,
          status: {complete, converged, iterationCount, iterationLimitReached, unresolvedCount}
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of outputs) buffer.destroy();
    parameters.destroy();
    elevation.destroy();
    validity?.destroy();
  }
}

type RangeImageReadback = Record<(typeof FLOAT_BANDS)[number] | 'sky', number[]> & {
  status: Record<(typeof STATUS_FIELDS)[number], number>;
};

function expectMatchesOracle(
  result: RangeImageReadback,
  scene: CameraRangeImageScene,
  absoluteTolerance: number
) {
  const oracle = computeTerrainCameraRangeImageOnCPU(scene);
  expect(result.sky).toEqual(Array.from(oracle.sky));
  for (const field of FLOAT_BANDS) {
    expect(result[field]).toHaveLength(oracle[field].length);
    for (const [index, expected] of oracle[field].entries()) {
      const actual = result[field][index];
      if (Number.isNaN(expected)) expect(actual).toBeNaN();
      else if (expected === Infinity) expect(actual).toBe(Infinity);
      else {
        expect(Number.isFinite(actual)).toBe(true);
        expect(Math.abs(actual - expected)).toBeLessThanOrEqual(absoluteTolerance);
      }
    }
  }
  expect(result.status).toMatchObject({
    complete: 1,
    converged: 1,
    iterationLimitReached: 0,
    unresolvedCount: 0
  });
  expect(result.status.iterationCount).toBeGreaterThan(0);
  expect(result.status.iterationCount).toBeLessThanOrEqual(16_384);
}

it.each([
  ['strided flat plane with a skewed camera and sheared raster', stridedFlat, 3e-5],
  ['tilted plane', tiltedPlane, 3e-5],
  ['first face of a block for an eye outside the grid', singleBlock, 3e-5],
  ['westbound block', westboundBlock, 3e-5],
  ['hit exactly at the distance cap', cappedBlock, 3e-5],
  ['front slope of a cone at a grid boundary', cone, 3e-5],
  ['first of two interior cell intersections', saddle, 3e-5],
  ['tangent interior cell intersection', tangentSaddle, 3e-5],
  ['ray just above an interior tangency', nearTangentMiss, 3e-5],
  ['calibrated boundary between valid terrain and a hole', blockWithHoles, 3e-5],
  ['invalid DEM', invalidBlock, 3e-5],
  ['no-data sentinel samples', noDataBlock, 3e-5],
  ['decimal no-data sentinel encoded as float32', decimalNoDataPlane, 3e-5],
  ['eye inside terrain', insideTerrain, 3e-5],
  ['curved plane at default refraction', curvedPlane, 0.04],
  ['full refraction with true spherical hit geometry', fullyRefractedPlane, 0.04]
] as const)('GPUTerrainCameraRangeImage matches the float64 reference for %s', async (_name, scene, tolerance) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(device, scene, undefined, async render => {
    expectMatchesOracle(await render(), scene, tolerance);
  });
});

it('GPUTerrainCameraRangeImage resolves both signs and equality at a grazing discriminant', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(device, nonDyadicTangent, undefined, async render => {
    const tangent = await render();
    expectMatchesOracle(tangent, nonDyadicTangent, 3e-5);
    expect(tangent.range[0]).toBeCloseTo(0.35 * Math.SQRT2, 5);
    const above = await render(aboveNonDyadicTangent.settings);
    expectMatchesOracle(above, aboveNonDyadicTangent, 3e-5);
    expect(above.sky).toEqual([1]);
    const below = await render(belowNonDyadicTangent.settings);
    expectMatchesOracle(below, belowNonDyadicTangent, 3e-5);
    expect(below.range[0]).toBeCloseTo(
      ((7 - Math.sqrt(TANGENT_HEIGHT_INCREMENT)) / 20) * Math.SQRT2,
      5
    );
  });
});

it('GPUTerrainCameraRangeImage keeps near-boundary eyes on the correct side of a wide DEM cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(device, widePlaneMaskedCell, undefined, async render => {
    const masked = await render();
    expectMatchesOracle(masked, widePlaneMaskedCell, 3e-5);
    expect(masked.sky).toEqual([1]);
    const valid = await render(widePlaneValidCell.settings);
    expectMatchesOracle(valid, widePlaneValidCell, 3e-5);
    expect(valid.range).toEqual([10]);
  });
});

it('GPUTerrainCameraRangeImage caps ground distance and admits a vertical hit beyond the cap in slant range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(device, obliqueGroundCap, undefined, async render => {
    const admitted = await render();
    expectMatchesOracle(admitted, obliqueGroundCap, 3e-5);
    expect(admitted.hitEast[0]).toBeCloseTo(10, 5);
    expect(admitted.range[0]).toBeCloseTo(10 * Math.SQRT2, 5);
    const clipped = await render(obliqueBeyondGroundCap.settings);
    expectMatchesOracle(clipped, obliqueBeyondGroundCap, 3e-5);
    expect(clipped.sky).toEqual([1]);
  });
  await withRangeImage(device, verticalPlane, undefined, async render => {
    const vertical = await render();
    expectMatchesOracle(vertical, verticalPlane, 3e-5);
    expect(vertical.range).toEqual([10]);
  });
});

it('GPUTerrainCameraRangeImage rewrites every output when a later frame misses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(device, singleBlock, undefined, async render => {
    expectMatchesOracle(await render(), singleBlock, 3e-5);
    expectMatchesOracle(await render(blockBeyondCap.settings), blockBeyondCap, 3e-5);
    expectMatchesOracle(await render(), singleBlock, 3e-5);
  });
});

it.each([
  'buffer',
  'texture'
] as const)('GPUTerrainCameraRangeImage applies calibration and validity to a DEM %s', async storageKind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(
    device,
    blockWithHoles,
    undefined,
    async render => {
      const calibrated = await render();
      expectMatchesOracle(calibrated, blockWithHoles, 3e-5);
      expect(calibrated.range[0]).toBeCloseTo(5.2, 5);
      const masked = await render(maskedBlock.settings);
      expectMatchesOracle(masked, maskedBlock, 3e-5);
      expect(masked.sky).toEqual([1]);
      expect(masked.range).toEqual([Infinity]);
    },
    storageKind
  );
});

it('GPUTerrainCameraRangeImage publishes the hit found on the final allowed visit with incomplete status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(device, verticalPlane, 2, async render => {
    const partial = await render();
    expect(partial.status).toEqual({
      complete: 0,
      converged: 0,
      iterationCount: 2,
      iterationLimitReached: 1,
      unresolvedCount: 1
    });
    expect(partial.sky).toEqual([0]);
    expect(partial.range).toEqual([10]);
    expect(partial.zDepth).toEqual([10]);
    expect(partial.hitEast[0]).toBeCloseTo(0, 6);
    expect(partial.hitNorth[0]).toBeCloseTo(0, 6);
    expect(partial.hitUp).toEqual([-10]);
  });
});

it('GPUTerrainCameraRangeImage distinguishes an exhausted trace from resolved sky and clears its status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRangeImage(device, singleBlock, 1, async render => {
    const exhausted = await render();
    expect(exhausted.status).toEqual({
      complete: 0,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1,
      unresolvedCount: 1
    });
    expect(exhausted.sky).toEqual([1]);
    expect(exhausted.range).toEqual([Infinity]);
    for (const field of ['zDepth', 'hitEast', 'hitNorth', 'hitUp'] as const) {
      expect(exhausted[field][0]).toBeNaN();
    }
    const lookingUp = {
      ...singleBlock,
      settings: {
        ...singleBlock.settings,
        eye: [1, 1, 20] as const,
        cameraToEnu: upward.settings.cameraToEnu
      }
    };
    // The root is inside the ray's footprint and the only visit available. A clear max bound
    // certifies sky here. Descending into even one child would exhaust the same budget.
    const clearedByPyramid = await render(lookingUp.settings);
    expectMatchesOracle(clearedByPyramid, lookingUp, 3e-5);
    expect(clearedByPyramid.status.iterationCount).toBe(1);
    expect((await render()).status.iterationLimitReached).toBe(1);
  });
});
