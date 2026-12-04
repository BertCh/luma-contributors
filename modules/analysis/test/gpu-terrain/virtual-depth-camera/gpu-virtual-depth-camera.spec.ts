// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Device, Texture} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUVirtualDepthCameraParameterValues,
  GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH,
  GPUVirtualDepthCamera,
  type GPUVirtualDepthCameraSettings
} from '../../../src/gpu-terrain/virtual-depth-camera/index';
import {VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD} from '../../../src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeVirtualDepthCameraReference,
  makeVirtualDepthCameraSettings,
  type VirtualDepthReferencePixel
} from './virtual-depth-camera-reference';

type CameraFrame = {
  depth: number[];
  incidenceAngle: number[];
  validity: number[];
  status: {
    complete: number;
    converged: number;
    iterationCount: number;
    iterationLimitReached: number;
  };
};

type CameraTestScene = {
  grid: GPURasterMetadata;
  imageWidth: number;
  imageHeight: number;
  elevation: readonly number[];
  maximumIterations?: number;
  buildingHeights?: readonly number[];
  calibration?: {scale: number; offset: number; noDataValue: number};
};

async function withCamera(
  device: Device,
  scene: CameraTestScene,
  exercise: (
    run: (
      settings: GPUVirtualDepthCameraSettings | Uint32Array,
      terrain?: readonly number[]
    ) => Promise<CameraFrame>
  ) => Promise<void>
) {
  const resources: {destroy(): void}[] = [];
  const own = <Resource extends {destroy(): void}>(resource: Resource) => {
    resources.push(resource);
    return resource;
  };
  try {
    const {grid, imageWidth, imageHeight} = scene;
    const pixelCount = imageWidth * imageHeight;
    const graph = new GPUCommandGraph(device);
    const makeField = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const buffer = own(createOutputBuffer(device, length));
      return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
    };
    const elevation = makeField('raw-terrain', 'float32', grid.width * grid.height);
    elevation.buffer.write(Float32Array.from(scene.elevation));
    const buildingTexture = scene.buildingHeights
      ? own(
          device.createTexture({
            format: 'r32float',
            width: grid.width,
            height: grid.height,
            usage: Texture.SAMPLE | Texture.COPY_DST
          })
        )
      : undefined;
    const buildingView =
      buildingTexture &&
      graph.createTextureView(
        graph.importTexture(
          {
            id: 'building-heights',
            format: 'r32float',
            width: grid.width,
            height: grid.height,
            usage: Texture.SAMPLE | Texture.COPY_DST
          },
          buildingTexture
        )
      );
    if (buildingTexture && scene.buildingHeights) {
      buildingTexture.writeData(Float32Array.from(scene.buildingHeights));
    }
    const parameters = own(
      new GPUParameterBuffer(device, {
        id: 'camera-parameters',
        format: 'uint32',
        length: GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH
      })
    );
    const depth = makeField('depth', 'float32', pixelCount);
    const incidenceAngle = makeField('incidence', 'float32', pixelCount);
    const validity = makeField('validity', 'uint32', pixelCount);
    const complete = makeField('complete', 'uint32', 1);
    const converged = makeField('converged', 'uint32', 1);
    const iterationCount = makeField('iteration-count', 'uint32', 1);
    const iterationLimitReached = makeField('iteration-limit-reached', 'uint32', 1);
    graph.add(
      new GPUVirtualDepthCamera({
        grid,
        imageWidth,
        imageHeight,
        maximumIterations: scene.maximumIterations,
        elevation: {
          id: 'elevation',
          format: 'float32',
          storage: {kind: 'buffer', values: elevation.view},
          ...scene.calibration
        },
        buildingHeights: buildingView
          ? {id: 'buildings', format: 'float32', storage: {kind: 'texture', view: buildingView}}
          : undefined,
        parameters: parameters.importToGraph(graph),
        output: {
          depth: depth.view,
          incidenceAngle: incidenceAngle.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            converged: converged.view,
            iterationCount: iterationCount.view,
            iterationLimitReached: iterationLimitReached.view
          }
        }
      })
    );
    const compiled = own(graph.compile());
    await exercise(async (settings, terrain) => {
      if (terrain) elevation.buffer.write(Float32Array.from(terrain));
      parameters.write(
        settings instanceof Uint32Array
          ? settings
          : getGPUVirtualDepthCameraParameterValues(settings)
      );
      submitGraph(device, compiled, undefined);
      const [depthValues, angles, valid, completeWords, convergedWords, counts, limitWords] =
        await Promise.all([
          readFloat32(depth.buffer),
          readFloat32(incidenceAngle.buffer),
          readUint32(validity.buffer),
          readUint32(complete.buffer),
          readUint32(converged.buffer),
          readUint32(iterationCount.buffer),
          readUint32(iterationLimitReached.buffer)
        ]);
      return {
        depth: depthValues,
        incidenceAngle: angles,
        validity: valid,
        status: {
          complete: completeWords[0],
          converged: convergedWords[0],
          iterationCount: counts[0],
          iterationLimitReached: limitWords[0]
        }
      };
    });
  } finally {
    for (const resource of resources.reverse()) resource.destroy();
  }
}

function compareImages(
  actual: CameraFrame,
  expected: readonly VirtualDepthReferencePixel[],
  depthTolerance = 0.0002
) {
  expect(actual.validity).toEqual(expected.map(pixel => pixel.validity));
  for (const [index, pixel] of expected.entries()) {
    if (pixel.validity) {
      expect(Number.isFinite(actual.depth[index])).toBe(true);
      expect(Number.isFinite(actual.incidenceAngle[index])).toBe(true);
      expect(Math.abs(actual.depth[index] - pixel.depth)).toBeLessThan(depthTolerance);
      // Incidence uses the shader's atan2, with the oracle using float64 acos.
      expect(Math.abs(actual.incidenceAngle[index] - pixel.incidenceAngle)).toBeLessThan(0.001);
    } else {
      expect(actual.depth[index]).toBeNaN();
      expect(actual.incidenceAngle[index]).toBeNaN();
    }
  }
}

it('projects a rotated and reflected affine at a large origin and replays a rolled camera', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const originX = 100_000_000;
  const originY = 200_000_000;
  const grid: GPURasterMetadata = {
    width: 6,
    height: 6,
    affine: [2, 1, originX, 1, -2, originY],
    pixelInterpretation: 'area'
  };
  const elevation = Array.from({length: 36}, (_, index) => (index % 6) + 2 * Math.floor(index / 6));
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [originX + 7.5, originY - 2.5, 10],
    focalLength: [8, 8],
    principalPoint: [1.5, 0.5]
  });
  await withCamera(device, {grid, imageWidth: 3, imageHeight: 2, elevation}, async run => {
    const frame = await run(settings);
    compareImages(frame, computeVirtualDepthCameraReference(settings, 3, 2, elevation));
    expect(frame.depth[0]).toBeCloseTo(4 / 0.9, 5);
    expect(frame.depth[1]).toBeCloseTo(4, 5);
    expect(frame.depth[2]).toBeCloseTo(4 / 1.1, 5);
    expect(frame.depth[4]).toBeCloseTo(4 / 1.075, 5);
    expect(frame.status.complete).toBe(1);

    const rolled = {...settings, cameraUp: [1, 0, 0] as const};
    const rolledFrame = await run(rolled);
    compareImages(rolledFrame, computeVirtualDepthCameraReference(rolled, 3, 2, elevation));
    expect(rolledFrame.depth[2]).toBeCloseTo(4 / 1.075, 5);
    expect(rolledFrame.depth[4]).toBeCloseTo(4 / 0.9, 5);
  });
});

it('uses the inverse transpose for normals under a nonsymmetric shear', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 3,
    height: 3,
    affine: [2, 1, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Array.from({length: 9}, (_, index) => (index % 3) + 2 * Math.floor(index / 3));
  const settings = makeVirtualDepthCameraSettings(grid, {cameraPosition: [1, 0.5, 5.25]});
  await withCamera(device, {grid, imageWidth: 1, imageHeight: 1, elevation}, async run => {
    const frame = await run(settings);
    compareImages(frame, computeVirtualDepthCameraReference(settings, 1, 1, elevation));
    expect(frame.depth[0]).toBeCloseTo(4, 6);
    // Substituting c=(x-y)/2 and r=y into h=c+2r gives h=x/2+3y/2.
    const incidence = Math.atan(Math.hypot(0.5, 1.5));
    expect(Math.abs(frame.incidenceAngle[0] - incidence)).toBeLessThan(0.001);
  });
});

it('uses the declared triangle diagonal on a noncoplanar square', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = [0, 0, 0, 4];
  const settings = makeVirtualDepthCameraSettings(grid, {cameraPosition: [0.25, 0.5, 5]});
  await withCamera(device, {grid, imageWidth: 1, imageHeight: 1, elevation}, async run => {
    const frame = await run(settings);
    compareImages(frame, computeVirtualDepthCameraReference(settings, 1, 1, elevation));
    // The row-side facet at (0.25, 0.5) has height 1. Bilinear gives 0.5 and the other diagonal gives 0.
    expect(frame.depth[0]).toBeCloseTo(4, 6);
    expect(Math.abs(frame.incidenceAngle[0] - Math.atan(4))).toBeLessThan(0.001);
  });
});

it('stops at the front of a building and preserves resolved pixels when another ray hits its budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 5,
    height: 3,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Array<number>(15).fill(0);
  // Only row zero contains a building. A flipped texture leaves this ray's row interval flat.
  const buildingHeights = elevation.map((_, index) => (index === 2 ? 4 : 0));
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [-1, 0.25, 1.75],
    cameraForward: [1, 0, 0],
    cameraUp: [0, 0, 1],
    focalLength: [8, 1]
  });
  const scene = {grid, imageWidth: 2, imageHeight: 2, elevation, buildingHeights};
  const oracle = computeVirtualDepthCameraReference(settings, 2, 2, elevation, buildingHeights);
  await withCamera(device, scene, async run => {
    const full = await run(settings);
    compareImages(full, oracle);
    // In cell (1,0), h = 4 * ((x - 1) - y), so h=1.75 at x=1.6875 for this ray.
    expect(full.depth[0]).toBeCloseTo(2.6875, 6);
    expect(full.status).toEqual({
      complete: 1,
      converged: 1,
      iterationCount: 2,
      iterationLimitReached: 0
    });
  });
  await withCamera(device, {...scene, maximumIterations: 1}, async run => {
    const truncated = await run(settings);
    compareImages(truncated, [{depth: NaN, incidenceAngle: NaN, validity: 0}, ...oracle.slice(1)]);
    expect(truncated.status).toEqual({
      complete: 0,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1
    });
    const outside = {...settings, cameraPosition: [10, 0.25, 1.75] as const};
    const cleared = await run(outside);
    compareImages(
      cleared,
      computeVirtualDepthCameraReference(outside, 2, 2, elevation, buildingHeights)
    );
    expect(cleared.status).toEqual({
      complete: 1,
      converged: 1,
      iterationCount: 0,
      iterationLimitReached: 0
    });
  });
});

it('clips zero depth and includes the far plane at either elevation datum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  await withCamera(
    device,
    {grid, imageWidth: 1, imageHeight: 1, elevation: [0, 0, 0, 0]},
    async run => {
      for (const datum of [3000, 0]) {
        const settings = makeVirtualDepthCameraSettings(grid, {
          cameraPosition: [0.5, 0.5, datum],
          maximumDepth: 1
        });
        const coincident = Array<number>(4).fill(datum);
        const zeroDepth = await run(settings, coincident);
        compareImages(zeroDepth, computeVirtualDepthCameraReference(settings, 1, 1, coincident));
        expect(zeroDepth.validity).toEqual([0]);
        expect(zeroDepth.status.complete).toBe(1);

        const lower = Array<number>(4).fill(datum - 1);
        const farHit = await run(settings, lower);
        compareImages(farHit, computeVirtualDepthCameraReference(settings, 1, 1, lower));
        expect(farHit.validity).toEqual([1]);
        expect(farHit.depth).toEqual([1]);
      }
    }
  );
});

it('includes a side-cell facet at a corner within the current iteration budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 3,
    height: 3,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = [NaN, 0, NaN, NaN, 0, 0, NaN, NaN, NaN];
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [0, 0, 1],
    principalPoint: [-0.5, 1.5],
    focalLength: [1, 1],
    maximumDepth: 1
  });
  // The ray is (depth, depth, 1-depth). Only cell (1,0) has a facet incident at (1,1).
  await withCamera(
    device,
    {grid, imageWidth: 1, imageHeight: 1, elevation, maximumIterations: 1},
    async run => {
      for (const clipping of [settings, {...settings, minimumDepth: 1, maximumDepth: 2}]) {
        const frame = await run(clipping);
        compareImages(frame, computeVirtualDepthCameraReference(clipping, 1, 1, elevation));
        expect(frame.depth).toEqual([1]);
        expect(frame.status).toEqual({
          complete: 1,
          converged: 1,
          iterationCount: 1,
          iterationLimitReached: 0
        });
      }
      // Add a different normal in cell (0,1). The flat column-side facet in (1,0) wins.
      const tiedElevation = [NaN, 0, NaN, 0, 0, 0, NaN, 2, NaN];
      const tied = await run(settings, tiedElevation);
      expect(tied.validity).toEqual([1]);
      expect(tied.depth).toEqual([1]);
      expect(Math.abs(tied.incidenceAngle[0] - Math.acos(1 / Math.sqrt(3)))).toBeLessThan(0.001);
    }
  );
});

it('orthonormalises a tolerated raw basis error before applying a large pixel slope', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 3,
    height: 2,
    affine: [8192, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Array<number>(6).fill(0);
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [0.5, 0.5, 1],
    focalLength: [1, 1],
    principalPoint: [-999.5, 0.5]
  });
  await withCamera(device, {grid, imageWidth: 1, imageHeight: 1, elevation}, async run => {
    const expected = await run(settings);
    compareImages(expected, computeVirtualDepthCameraReference(settings, 1, 1, elevation));
    const parameters = getGPUVirtualDepthCameraParameterValues(settings);
    new Float32Array(parameters.buffer)[VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD.right + 2] = 0.0009;
    const raw = await run(parameters);
    expect(raw.validity).toEqual([1]);
    expect(raw.depth).toEqual([1]);
    expect(raw).toEqual(expected);
  });
});

it('quantises to opposite bins on either side of a represented non-binary midpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Array<number>(4).fill(0);
  const depthResolution = 0.1;
  const representedResolution = Math.fround(depthResolution);
  await withCamera(device, {grid, imageWidth: 1, imageHeight: 1, elevation}, async run => {
    // The second pair also exercises the quotient bits beyond the initial integer division.
    for (const [lowerBin, depths] of [
      [2, [0.25, 0.25 + 2 ** -25]],
      [642, [64.25, 64.25 + 2 ** -17]]
    ] as const) {
      const midpoint = (lowerBin + 0.5) * representedResolution;
      expect(depths[0]).toBeLessThan(midpoint);
      expect(depths[1]).toBeGreaterThan(midpoint);
      for (const [index, depth] of depths.entries()) {
        const settings = makeVirtualDepthCameraSettings(grid, {
          cameraPosition: [0.5, 0.5, depth],
          depthResolution
        });
        const frame = await run(settings);
        compareImages(frame, computeVirtualDepthCameraReference(settings, 1, 1, elevation));
        expect(frame.depth).toEqual([Math.fround((lowerBin + index) * representedResolution)]);
      }
    }
    const farPlane = makeVirtualDepthCameraSettings(grid, {
      cameraPosition: [0.5, 0.5, 0.9375],
      maximumDepth: 1,
      depthResolution: 0.2
    });
    const atFarPlane = await run(farPlane);
    expect(atFarPlane.validity).toEqual([1]);
    expect(atFarPlane.depth).toEqual([1]);

    const finerThanFloat32 = makeVirtualDepthCameraSettings(grid, {
      cameraPosition: [0.5, 0.5, 32],
      depthResolution: Math.fround(0.000001)
    });
    expect((await run(finerThanFloat32)).depth).toEqual([32]);
  });
});

it('keeps an out-of-range terrain band missing even when the building cancels its magnitude', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Array<number>(4).fill(-10_000_001);
  const buildingHeights = Array<number>(4).fill(10_000_000);
  const settings = makeVirtualDepthCameraSettings(grid);
  await withCamera(
    device,
    {grid, imageWidth: 1, imageHeight: 1, elevation, buildingHeights},
    async run => {
      const missing = await run(settings);
      compareImages(
        missing,
        computeVirtualDepthCameraReference(settings, 1, 1, elevation, buildingHeights)
      );
      expect(missing.validity).toEqual([0]);
      expect(missing.status.complete).toBe(1);
      const inRange = Array<number>(4).fill(-10_000_000);
      const hit = await run(settings, inRange);
      compareImages(
        hit,
        computeVirtualDepthCameraReference(settings, 1, 1, inRange, buildingHeights)
      );
      expect(hit.depth).toEqual([10]);
    }
  );
});

it('honors calibrated no-data facets, axial clipping, half-bin quantisation and invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const rawElevation = [1, 1, 65535, 1];
  const elevation = [0, 0, NaN, 0];
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [0.5, 0.5, 2.25],
    principalPoint: [1, 0.5],
    depthResolution: 0.5
  });
  await withCamera(
    device,
    {
      grid,
      imageWidth: 2,
      imageHeight: 1,
      elevation: rawElevation,
      calibration: {scale: 2, offset: -2, noDataValue: 65535}
    },
    async run => {
      const first = await run(settings);
      compareImages(first, computeVirtualDepthCameraReference(settings, 2, 1, elevation));
      expect(first.depth[1]).toBe(2.5);
      expect(first.status).toEqual({
        complete: 1,
        converged: 1,
        iterationCount: 1,
        iterationLimitReached: 0
      });

      const clipped = {...settings, maximumDepth: 2.375};
      compareImages(
        await run(clipped),
        computeVirtualDepthCameraReference(clipped, 2, 1, elevation)
      );
      const nearClipped = {...settings, minimumDepth: 2.375};
      compareImages(
        await run(nearClipped),
        computeVirtualDepthCameraReference(nearClipped, 2, 1, elevation)
      );

      for (const [wordIndex, wordValue] of [
        [VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD.focalLength, 0x7fc00000],
        [VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD.depthResolution, 0x00000001]
      ] as const) {
        const invalidParameters = getGPUVirtualDepthCameraParameterValues(settings);
        invalidParameters[wordIndex] = wordValue;
        const invalid = await run(invalidParameters);
        expect(invalid.validity).toEqual([0, 0]);
        expect(invalid.depth.every(Number.isNaN)).toBe(true);
        expect(invalid.incidenceAngle.every(Number.isNaN)).toBe(true);
        expect(invalid.status).toEqual({
          complete: 0,
          converged: 0,
          iterationCount: 0,
          iterationLimitReached: 0
        });
        expect(await run(settings)).toEqual(first);
      }
    }
  );
});

it('steps both axes at an exact corner and resolves a hit on its last allowed iteration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 4,
    height: 4,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Array.from({length: 16}, (_, index) => (index % 4 === 1 ? 4 : 0));
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [3.5, 3.5, 2],
    cameraForward: [-1, -1, 0],
    cameraUp: [0, 0, 1]
  });
  const scene = {grid, imageWidth: 1, imageHeight: 1, elevation};
  await withCamera(device, {...scene, maximumIterations: 2}, async run => {
    const frame = await run(settings);
    compareImages(frame, computeVirtualDepthCameraReference(settings, 1, 1, elevation));
    expect(frame.depth[0]).toBeCloseTo(2 * Math.SQRT2, 5);
    expect(frame.incidenceAngle[0]).toBeCloseTo(Math.acos(4 / Math.sqrt(34)), 3);
    expect(frame.status).toEqual({
      complete: 1,
      converged: 1,
      iterationCount: 2,
      iterationLimitReached: 0
    });
  });
  await withCamera(device, {...scene, maximumIterations: 0}, async run => {
    const frame = await run(settings);
    compareImages(frame, [{depth: NaN, incidenceAngle: NaN, validity: 0}]);
    expect(frame.status).toEqual({
      complete: 0,
      converged: 0,
      iterationCount: 0,
      iterationLimitReached: 1
    });
  });
});

it('replays counter-based Gaussian depth noise and grazing-angle dropout with the same seed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 9,
    height: 9,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Array<number>(81).fill(0);
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [4, -4, 1],
    principalPoint: [4, 2],
    focalLength: [1, 1],
    seed: 0xdeadbeef,
    depthSigmaIntercept: 0.03,
    depthSigmaSlope: 0.08
  });
  await withCamera(device, {grid, imageWidth: 8, imageHeight: 4, elevation}, async run => {
    const first = await run(settings);
    compareImages(first, computeVirtualDepthCameraReference(settings, 8, 4, elevation), 0.001);
    expect(first.validity.every(value => value === 1)).toBe(true);
    expect(first.depth.some(value => Math.abs(value - 1) > 0.04)).toBe(true);
    const greaterDepth = {...settings, cameraPosition: [4, -4, 1.125] as const};
    compareImages(
      await run(greaterDepth),
      computeVirtualDepthCameraReference(greaterDepth, 8, 4, elevation),
      0.001
    );

    const dropout = {...settings, incidenceDropout: 0.8};
    const dropped = await run(dropout);
    compareImages(dropped, computeVirtualDepthCameraReference(dropout, 8, 4, elevation), 0.001);
    expect(dropped.validity).toContain(0);
    expect(dropped.validity).toContain(1);
    expect(dropped.status.complete).toBe(1);
    expect(await run(dropout)).toEqual(dropped);

    const differentSeed = {...settings, seed: 0xdeadbeee};
    const changed = await run(differentSeed);
    compareImages(
      changed,
      computeVirtualDepthCameraReference(differentSeed, 8, 4, elevation),
      0.001
    );
    expect(changed.depth).not.toEqual(first.depth);
    expect(await run(settings)).toEqual(first);
  });
});
