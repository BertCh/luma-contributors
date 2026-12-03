// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUTerrainCameraRangeImageParameterValues} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';
import {
  GPUTerrainCameraRangeImage,
  type GPUTerrainCameraRangeImageOutput
} from '../../../src/gpu-terrain/camera-range-image/gpu-terrain-camera-range-image';
import {
  GPUPhotoTerrainDrape,
  type GPUPhotoTerrainDrapeOutput
} from '../../../src/gpu-terrain/photo-terrain-drape/gpu-photo-terrain-drape';
import {getGPUPhotoTerrainDrapeParameterValues} from '../../../src/gpu-terrain/photo-terrain-drape/photo-terrain-drape-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computePhotoTerrainDrapeOnCPU,
  type PhotoDrapeOracleScene
} from './photo-terrain-drape-oracle';
import {
  CLOSE_GROUND_CELL,
  createAnisotropicAffineScene,
  createCloseGroundScene,
  createConflictingGainScene,
  createCurvedScene,
  createNearHorizonScene,
  createGainScene,
  createPercentageCloserScene,
  createRidgeScene,
  createSlopedColorScene,
  RIDGE_FRONT_CELL,
  RIDGE_VALLEY_CELL
} from './photo-terrain-drape-scenes';

type DrapeReadback = {
  color: number[];
  photoIndex: number[];
  viewAngle: number[];
  groundSamplingDistance: number[];
  validity: number[];
  exposureGain: number[];
  whiteBalanceGain: number[];
  complete: number;
  approximation: number;
  firstProducedRange?: number[];
};

type DrapeReplay = {
  certificates?: readonly number[];
  depthBias?: number;
  minimumVisibility?: number;
};

async function withDrape(
  device: Device,
  scene: PhotoDrapeOracleScene,
  check: (run: (replay?: DrapeReplay) => Promise<DrapeReadback>) => Promise<void>,
  useGPUProducer = false
) {
  const graph = new GPUCommandGraph(device);
  const resources: Buffer[] = [];
  const inputs = new Map<string, Buffer>();
  const outputs = new Map<string, Buffer>();
  const cellCount = scene.grid.width * scene.grid.height;

  const importInput = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    name: string,
    data: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, data);
    resources.push(buffer);
    inputs.set(name, buffer);
    return importGraphBuffer(
      graph,
      name,
      buffer,
      format,
      data.length / (format === 'float32x4' ? 4 : 1)
    );
  };

  const makeOutput = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const components = format === 'float32x4' ? 4 : format === 'float32x3' ? 3 : 1;
    const buffer = createOutputBuffer(device, components * length);
    resources.push(buffer);
    outputs.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };

  const gpuDevice = device.handle as GPUDevice;
  gpuDevice.pushErrorScope('validation');
  try {
    const elevation = {
      id: 'terrain',
      format: 'float32' as const,
      storage: {
        kind: 'buffer' as const,
        values: importInput('elevation', scene.elevation, 'float32')
      },
      validity: scene.validity ? importInput('dem-validity', scene.validity, 'uint32') : undefined,
      scale: scene.scale,
      offset: scene.offset,
      noDataValue: scene.noDataValue
    };
    const photos = scene.photos.map((photo, index) => {
      const {imageWidth, imageHeight, rangeStride} = photo;
      const cameraParameters = importInput(
        `camera-${index}`,
        getGPUTerrainCameraRangeImageParameterValues(photo.camera, scene.grid),
        'float32'
      );
      const pixels = importInput(`pixels-${index}`, photo.pixels, 'float32x4');
      if (useGPUProducer) {
        const rangeLength = photo.range.length;
        const rangeOutput: GPUTerrainCameraRangeImageOutput = {
          range: makeOutput(`range-${index}`, 'float32', rangeLength),
          zDepth: makeOutput(`z-depth-${index}`, 'float32', rangeLength),
          hitEast: makeOutput(`east-${index}`, 'float32', rangeLength),
          hitNorth: makeOutput(`north-${index}`, 'float32', rangeLength),
          hitUp: makeOutput(`up-${index}`, 'float32', rangeLength),
          sky: makeOutput(`sky-${index}`, 'uint32', rangeLength),
          status: {
            complete: makeOutput(`range-complete-${index}`, 'uint32', 1),
            converged: makeOutput(`range-converged-${index}`, 'uint32', 1),
            iterationCount: makeOutput(`range-iterations-${index}`, 'uint32', 1),
            iterationLimitReached: makeOutput(`range-limited-${index}`, 'uint32', 1),
            unresolvedCount: makeOutput(`range-unresolved-${index}`, 'uint32', 1)
          }
        };
        graph.add(
          new GPUTerrainCameraRangeImage(graph, {
            id: `range-image-${index}`,
            grid: scene.grid,
            elevation,
            imageWidth,
            imageHeight,
            stride: rangeStride,
            parameters: cameraParameters,
            output: rangeOutput
          })
        );
        return {
          imageWidth,
          imageHeight,
          rangeStride,
          cameraParameters,
          pixels,
          range: rangeOutput.range,
          rangeComplete: rangeOutput.status.complete
        };
      }
      return {
        imageWidth,
        imageHeight,
        rangeStride,
        cameraParameters,
        pixels,
        range: importInput(`range-${index}`, photo.range, 'float32'),
        rangeComplete:
          photo.rangeComplete === undefined
            ? undefined
            : importInput(`certificate-${index}`, new Uint32Array([photo.rangeComplete]), 'uint32')
      };
    });
    const parameters = importInput(
      'settings',
      getGPUPhotoTerrainDrapeParameterValues(scene.settings ?? {}, scene.grid),
      'float32'
    );
    const output: GPUPhotoTerrainDrapeOutput = {
      color: makeOutput('color', 'float32x4', cellCount),
      photoIndex: makeOutput('photoIndex', 'uint32', cellCount),
      viewAngle: makeOutput('viewAngle', 'float32', cellCount),
      groundSamplingDistance: makeOutput('groundSamplingDistance', 'float32', cellCount),
      validity: makeOutput('validity', 'uint32', cellCount),
      exposureGain: makeOutput('exposureGain', 'float32', photos.length),
      whiteBalanceGain: makeOutput('whiteBalanceGain', 'float32x3', photos.length),
      status: {
        complete: makeOutput('complete', 'uint32', 1),
        approximation: makeOutput('approximation', 'uint32', 1)
      }
    };
    graph.add(
      new GPUPhotoTerrainDrape(graph, {
        grid: scene.grid,
        elevation,
        photos,
        parameters,
        overlapPairs: scene.overlapPairs,
        visibility: scene.visibility,
        output
      })
    );
    const compiled = graph.compile();
    try {
      await check(async ({certificates, depthBias, minimumVisibility} = {}) => {
        if (certificates) {
          certificates.forEach((value, index) =>
            inputs.get(`certificate-${index}`)!.write(new Uint32Array([value]))
          );
        }
        if (depthBias !== undefined || minimumVisibility !== undefined) {
          inputs.get('settings')!.write(
            getGPUPhotoTerrainDrapeParameterValues(
              {
                ...scene.settings,
                depthBias: depthBias ?? scene.settings?.depthBias,
                minimumVisibility: minimumVisibility ?? scene.settings?.minimumVisibility
              },
              scene.grid
            )
          );
        }
        submitGraph(device, compiled);
        const [
          color,
          photoIndex,
          viewAngle,
          groundSamplingDistance,
          validity,
          exposureGain,
          whiteBalanceGain,
          [complete],
          [approximation],
          firstProducedRange
        ] = await Promise.all([
          readFloat32(outputs.get('color')!),
          readUint32(outputs.get('photoIndex')!),
          readFloat32(outputs.get('viewAngle')!),
          readFloat32(outputs.get('groundSamplingDistance')!),
          readUint32(outputs.get('validity')!),
          readFloat32(outputs.get('exposureGain')!),
          readFloat32(outputs.get('whiteBalanceGain')!),
          readUint32(outputs.get('complete')!),
          readUint32(outputs.get('approximation')!),
          useGPUProducer ? readFloat32(outputs.get('range-0')!) : undefined
        ]);
        return {
          color,
          photoIndex,
          viewAngle,
          groundSamplingDistance,
          validity,
          exposureGain,
          whiteBalanceGain,
          complete,
          approximation,
          firstProducedRange
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of resources) buffer.destroy();
    const validationError = await gpuDevice.popErrorScope();
    expect(validationError?.message).toBeUndefined();
  }
}

function expectMatchesOracle(actual: DrapeReadback, scene: PhotoDrapeOracleScene) {
  const expected = computePhotoTerrainDrapeOnCPU(scene);
  expect(actual.approximation).toBe(expected.approximation);
  expect(actual.complete).toBe(expected.complete);
  expect(actual.validity).toEqual(Array.from(expected.validity));
  expect(actual.photoIndex).toEqual(Array.from(expected.photoIndex));
  // Float32 gain and angle rounding, and the relative GSD allowance for the curved scene.
  const tolerances = {
    color: 0.0002,
    viewAngle: 0.0003,
    groundSamplingDistance: 0.0003,
    exposureGain: 0.0002,
    whiteBalanceGain: 0.0002
  } as const;
  for (const [name, tolerance] of Object.entries(tolerances) as [
    keyof typeof tolerances,
    number
  ][]) {
    expect(actual[name]).toHaveLength(expected[name].length);
    for (const [index, value] of expected[name].entries()) {
      const result = actual[name][index];
      if (Number.isNaN(value)) expect(result, `${name}[${index}]`).toBeNaN();
      else {
        expect(Number.isFinite(result), `${name}[${index}]`).toBe(true);
        expect(Math.abs(result - value), `${name}[${index}]`).toBeLessThanOrEqual(
          tolerance * Math.max(1, Math.abs(value))
        );
      }
    }
  }
}

it('drapes the front slope and valley with separately visible photos using GPU range production', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createRidgeScene();
  await withDrape(
    device,
    scene,
    async run => {
      const actual = await run();
      expect(actual.complete).toBe(1);
      const expected = computePhotoTerrainDrapeOnCPU(scene);
      for (const index of [RIDGE_FRONT_CELL, RIDGE_VALLEY_CELL]) {
        expect(actual.validity[index]).toBe(1);
        expect(actual.photoIndex[index]).toBe(expected.photoIndex[index]);
        const color = actual.color.slice(4 * index, 4 * index + 4);
        expect(color.every(Number.isFinite)).toBe(true);
        for (const [channel, value] of color.entries()) {
          expect(value).toBeCloseTo(expected.color[4 * index + channel], 5);
        }
      }
      expect(actual.photoIndex[RIDGE_VALLEY_CELL]).toBe(1);
    },
    true
  );
  const firstOnly = {...scene, photos: scene.photos.slice(0, 1)};
  await withDrape(device, firstOnly, async run => {
    const actual = await run();
    expectMatchesOracle(actual, firstOnly);
    expect(actual.photoIndex[RIDGE_VALLEY_CELL]).toBe(0xffffffff);
  });
});

it('uses the last tile in RGB medians, fits a pair chain and resets gains on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createGainScene();
  await withDrape(device, scene, async run => {
    const result = await run();
    expectMatchesOracle(result, scene);
    expect(result.exposureGain[0]).toBeCloseTo(1.25, 2);
    expect(result.exposureGain[1]).toBeCloseTo(0.8, 2);
    expect(result.exposureGain[3]).toBe(1);
    expect(result.whiteBalanceGain[2]).toBeCloseTo(1.25, 2);
    const replay = await run({certificates: [0, 1, 0, 1]});
    expectMatchesOracle(replay, {
      ...scene,
      photos: scene.photos.map((photo, index) => ({...photo, rangeComplete: index % 2}))
    });
    expect(replay.exposureGain).toEqual([1, 1, 1, 1]);
    expect(replay.photoIndex[144]).toBe(1);
  });
});

it('performs comparison-before-interpolation with strided ranges and applies replayed bias', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createPercentageCloserScene();
  await withDrape(device, scene, async run => {
    const result = await run();
    expectMatchesOracle(result, scene);
    expect(result.validity[4]).toBe(1);
    // Only the top-left comparison passes. The projected range fractions are 1/4 and 3/4,
    // so its weighted vote is 3/16, below 0.2 and above the initial threshold of 0.18.
    const strict = await run({minimumVisibility: 0.2});
    expectMatchesOracle(strict, {...scene, settings: {...scene.settings, minimumVisibility: 0.2}});
    expect(strict.validity[4]).toBe(0);
    const relaxed = await run({depthBias: 10});
    expectMatchesOracle(relaxed, {...scene, settings: {...scene.settings, depthBias: 10}});
  });
  const nearest = {...scene, visibility: 'nearest'} as const;
  await withDrape(device, nearest, async run => {
    const result = await run();
    expectMatchesOracle(result, nearest);
    expect(result.validity[4]).toBe(0);
  });
});

it('projects a curved range in the matched apparent camera frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createCurvedScene();
  await withDrape(device, scene, async run => {
    const result = await run();
    expectMatchesOracle(result, scene);
    expect(result.validity[4]).toBe(1);
  });
});

it('computes surface metrics on a sheared affine and samples linear color around transparent pixels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createSlopedColorScene();
  await withDrape(device, scene, async run => {
    const result = await run();
    expectMatchesOracle(result, scene);
    expect(result.viewAngle[4]).toBeCloseTo(Math.atan(0.5), 5);
    expect(result.groundSamplingDistance[4]).toBeCloseTo(1.25 ** 0.25, 5);
  });
});

it.each([
  false,
  true
])('passes a certified 10 m hit from the range producer with a 1 m ground cutoff and fractional eye %s', async fractionalEye => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createCloseGroundScene(fractionalEye);
  await withDrape(
    device,
    scene,
    async run => {
      const result = await run();
      expect(result.complete).toBe(1);
      expect(result.validity[CLOSE_GROUND_CELL]).toBe(1);
      expect(result.photoIndex[CLOSE_GROUND_CELL]).toBe(0);
      const expected = computePhotoTerrainDrapeOnCPU(scene);
      const offset = 4 * CLOSE_GROUND_CELL;
      for (let channel = 0; channel < 4; channel++) {
        expect(result.color[offset + channel]).toBeCloseTo(expected.color[offset + channel], 5);
      }
      expect(result.color[offset]).toBeCloseTo(fractionalEye ? 0.225 : 0.3, 5);
      expect(result.color[offset + 1]).toBeCloseTo(fractionalEye ? 0.375 : 0.3, 5);
      if (!fractionalEye) {
        expect(result.firstProducedRange?.[24]).toBeCloseTo(10, 6);
        expect(result.viewAngle[CLOSE_GROUND_CELL]).toBe(0);
        expect(result.groundSamplingDistance[CLOSE_GROUND_CELL]).toBeCloseTo(0.5, 6);
      }
    },
    true
  );
});

it('matches finite-difference pixel density near the refracted horizon', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createNearHorizonScene();
  await withDrape(device, scene, async run => {
    const result = await run();
    expectMatchesOracle(result, scene);
    expect(result.validity[4]).toBe(1);
    expect(result.groundSamplingDistance[4]).toBeGreaterThan(20);
  });
});

it('keeps the vertical normal under extreme affine anisotropy', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createAnisotropicAffineScene();
  await withDrape(device, scene, async run => {
    const result = await run();
    expectMatchesOracle(result, scene);
    expect(result.validity[0]).toBe(1);
    expect(result.viewAngle[0]).toBe(0);
    expect(result.groundSamplingDistance[0]).toBeCloseTo(1, 6);
  });
});

it.each([
  true,
  false
])('ignores unsupported pairs and uses Huber reweighting (single overlap %s)', async singleOverlap => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createConflictingGainScene(singleOverlap);
  await withDrape(device, scene, async run => {
    const result = await run();
    if (singleOverlap) expect(result.exposureGain).toEqual([1, 1]);
    else {
      // Both visible photos have unit alpha at these exact pixel centers. The earlier
      // photo wins even though its neighboring texel across the boundary is transparent.
      expect(result.photoIndex[239]).toBe(1);
      expect(result.photoIndex[240]).toBe(0);
      expect(result.exposureGain[0]).toBeCloseTo(1.63492335, 4);
      expect(result.exposureGain[2]).toBeCloseTo(1 / 1.63492335, 4);
    }
    expectMatchesOracle(result, scene);
  });
});
