// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUImagePlaneSweepDepth,
  type GPUImagePlaneSweepDepthProps
} from '../../../src/raster-analysis/multiview-depth/plane-sweep/gpu-image-plane-sweep-depth';
import {GPUImagePlaneSweepDepthOperation} from '../../../src/raster-analysis/multiview-depth/plane-sweep/gpu-image-plane-sweep-depth-operation';
import {
  getGPUImagePlaneSweepDepthParameterValues,
  getGPUImagePlaneSweepDepthSourcePixelOriginValues
} from '../../../src/raster-analysis/multiview-depth/plane-sweep/plane-sweep-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  packPlaneSweepCameras,
  scorePlaneSweepPixel,
  type PlaneSweepCamera,
  type PlaneSweepScene
} from './plane-sweep-depth-reference';
import {
  CHECK_PIXEL,
  intersectScenePlane,
  KNOWN_PLANE_X,
  makeCroppedPointScene,
  MASKED_PIXEL,
  projectToSource,
  REFERENCE_WINDOW
} from './plane-sweep-points-reference';

function getParameters(scene: PlaneSweepScene) {
  return getGPUImagePlaneSweepDepthParameterValues({
    minimumDepth: scene.depths[0],
    maximumDepth: scene.depths[scene.depths.length - 1],
    maximumPhotometricError: scene.maximumError
  });
}

const SWEEP_OUTPUT_NAMES = [
  'depth',
  'selectedPlane',
  'support',
  'ambiguity',
  'validity',
  'complete',
  'approximation'
] as const;

it('publishes cropped points and preserves all sweep words across textured, tied and invalid replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const scene = makeCroppedPointScene();
  const {width, height} = scene;
  const pixelCount = width * height;
  const sentinel = 147;

  function importBuffer<Format extends 'float32' | 'uint32' | 'float32x3'>(
    buffer: Buffer,
    format: Format,
    length: number,
    byteOffset = 0
  ) {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `points-buffer-${buffers.length}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset})};
  }
  function makeSweepOutputs() {
    const {device} = graph;
    const depth = importBuffer(createOutputBuffer(device, pixelCount), 'float32', pixelCount);
    const selectedPlane = importBuffer(
      createOutputBuffer(device, pixelCount),
      'uint32',
      pixelCount
    );
    const support = importBuffer(createOutputBuffer(device, pixelCount), 'uint32', pixelCount);
    const ambiguity = importBuffer(createOutputBuffer(device, pixelCount), 'float32', pixelCount);
    const validity = importBuffer(createOutputBuffer(device, pixelCount), 'uint32', pixelCount);
    const complete = importBuffer(createOutputBuffer(device, 1), 'uint32', 1);
    const approximation = importBuffer(createOutputBuffer(device, 1), 'uint32', 1);
    return {
      views: {
        depth: depth.view,
        selectedPlane: selectedPlane.view,
        support: support.view,
        ambiguity: ambiguity.view,
        validity: validity.view,
        status: {complete: complete.view, approximation: approximation.view}
      },
      buffers: {
        depth: depth.buffer,
        selectedPlane: selectedPlane.buffer,
        support: support.buffer,
        ambiguity: ambiguity.buffer,
        validity: validity.buffer,
        complete: complete.buffer,
        approximation: approximation.buffer
      }
    };
  }

  try {
    const cameras = packPlaneSweepCameras(scene.cameras);
    const image = importBuffer(
      createInputBuffer(device, scene.image),
      'float32',
      scene.image.length
    );
    const mask = importBuffer(createInputBuffer(device, scene.mask!), 'uint32', scene.mask!.length);
    const prior = importBuffer(createInputBuffer(device, scene.prior!), 'float32', pixelCount);
    const priorMask = importBuffer(
      createInputBuffer(device, scene.priorMask!),
      'uint32',
      pixelCount
    );
    const intrinsics = importBuffer(
      createInputBuffer(device, cameras.intrinsics),
      'float32',
      cameras.intrinsics.length
    );
    const extrinsics = importBuffer(
      createInputBuffer(device, cameras.extrinsics),
      'float32',
      cameras.extrinsics.length
    );
    const parameters = importBuffer(createInputBuffer(device, getParameters(scene)), 'float32', 3);
    const sourcePixelOrigin = importBuffer(
      createInputBuffer(
        device,
        getGPUImagePlaneSweepDepthSourcePixelOriginValues(REFERENCE_WINDOW.sourcePixelOrigin)
      ),
      'uint32',
      2
    );
    const inputComplete = importBuffer(createInputBuffer(device, Uint32Array.of(1)), 'uint32', 1);
    const positions = importBuffer(
      createOutputBuffer(device, pixelCount * 3 + 2),
      'float32x3',
      pixelCount,
      4
    );
    positions.buffer.write(new Float32Array(pixelCount * 3 + 2).fill(sentinel));
    const pixelRows = importBuffer(createOutputBuffer(device, pixelCount), 'uint32', pixelCount);
    const pointValidity = importBuffer(
      createOutputBuffer(device, pixelCount),
      'uint32',
      pixelCount
    );
    const baseline = makeSweepOutputs();
    const enhanced = makeSweepOutputs();
    const sharedProps = {
      device,
      grid: {width, height},
      viewCount: scene.cameras.length,
      planeCount: scene.depths.length,
      minimumSupport: scene.minimumSupport,
      image: {
        id: 'image',
        format: 'float32',
        storage: {kind: 'buffer', values: image.view},
        validity: mask.view
      },
      prior: {
        id: 'prior',
        format: 'float32',
        storage: {kind: 'buffer', values: prior.view},
        validity: priorMask.view
      },
      intrinsics: intrinsics.view,
      extrinsics: extrinsics.view,
      parameters: parameters.view,
      inputStatus: {complete: inputComplete.view}
    } satisfies Omit<GPUImagePlaneSweepDepthProps, 'output'>;
    graph.add(
      new GPUImagePlaneSweepDepth({...sharedProps, id: 'depth-only', output: baseline.views})
    );
    graph.add(
      new GPUImagePlaneSweepDepth({
        ...sharedProps,
        referenceImageWindow: {...REFERENCE_WINDOW, sourcePixelOrigin: sourcePixelOrigin.view},
        output: {
          ...enhanced.views,
          points: {
            positions: positions.view,
            pixelRows: pixelRows.view,
            validity: pointValidity.view
          }
        }
      })
    );
    compiled = graph.compile();

    async function readPoints() {
      for (const name of SWEEP_OUTPUT_NAMES) {
        // Read uint32 words even for float outputs, so this also checks NaN bit patterns.
        expect(await readUint32(enhanced.buffers[name]), `${name} words`).toEqual(
          await readUint32(baseline.buffers[name])
        );
      }
      const packed = await readFloat32(positions.buffer);
      expect(packed[0]).toBe(sentinel);
      expect(packed[packed.length - 1]).toBe(sentinel);
      return {
        coordinates: packed.slice(1, -1),
        pixelRows: await readUint32(pixelRows.buffer),
        validity: await readUint32(pointValidity.buffer)
      };
    }

    function expectPoint(
      rows: Awaited<ReturnType<typeof readPoints>>,
      column: number,
      row: number,
      depth?: number,
      origin: readonly [number, number] = REFERENCE_WINDOW.sourcePixelOrigin
    ) {
      const index = row * width + column;
      const sourceColumn = origin[0] + column;
      const sourceRow = origin[1] + row;
      expect(rows.pixelRows[index]).toBe(sourceRow * REFERENCE_WINDOW.sourceWidth + sourceColumn);
      const point = [
        rows.coordinates[3 * index],
        rows.coordinates[3 * index + 1],
        rows.coordinates[3 * index + 2]
      ] as const;
      if (depth === undefined) {
        expect(rows.validity[index]).toBe(0);
        for (const coordinate of point) expect(coordinate).toBeNaN();
        return;
      }
      expect(rows.validity[index]).toBe(1);
      const expected = intersectScenePlane(sourceColumn, sourceRow, depth - 2);
      const projected = projectToSource(point);
      const source = [sourceColumn, sourceRow, depth];
      for (let axis = 0; axis < 3; axis++) {
        // Covers float32 rounding while resolving the fixture's nonorthogonality.
        expect(Math.abs(point[axis] - expected[axis])).toBeLessThanOrEqual(4e-6);
        expect(Math.abs(projected[axis] - source[axis])).toBeLessThanOrEqual(8e-6);
      }
    }

    submitGraph(device, compiled);
    const textured = await readPoints();
    expect(await readUint32(enhanced.buffers.complete)).toEqual([1]);
    expect(await readUint32(enhanced.buffers.approximation)).toEqual([1]);
    expect(await readUint32(enhanced.buffers.validity)).toEqual(textured.validity);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const reference = scorePlaneSweepPixel(scene, column, row);
        if (reference.validity) expect(reference.depth - 2).toBe(KNOWN_PLANE_X);
        expectPoint(textured, column, row, reference.validity ? reference.depth : undefined);
      }
    }
    expectPoint(textured, ...MASKED_PIXEL);
    const checkIndex = CHECK_PIXEL[1] * width + CHECK_PIXEL[0];
    expect(textured.pixelRows[checkIndex]).toBe(257);

    // Move the crop one column right on all views of the same linear ramp.
    const movedOrigin = [8, 11] as const;
    const movedIntrinsics = cameras.intrinsics.slice();
    for (let view = 0; view < scene.cameras.length; view++) movedIntrinsics[view * 9 + 2] -= 1;
    image.buffer.write(scene.image.map(value => value + 1 / 32));
    intrinsics.buffer.write(movedIntrinsics);
    sourcePixelOrigin.buffer.write(getGPUImagePlaneSweepDepthSourcePixelOriginValues(movedOrigin));
    submitGraph(device, compiled);
    const moved = await readPoints();
    expect(moved.pixelRows[checkIndex]).toBe(258);
    expectPoint(moved, ...CHECK_PIXEL, 4, movedOrigin);
    expectPoint(moved, ...MASKED_PIXEL, undefined, movedOrigin);

    // A malformed resident origin must never wrap and must clear the previous point rows.
    sourcePixelOrigin.buffer.write(Uint32Array.of(0xffffffff, 11));
    submitGraph(device, compiled);
    const outside = await readPoints();
    expect(outside.pixelRows).toEqual(new Array(pixelCount).fill(0xffffffff));
    expect(outside.validity).toEqual(new Array(pixelCount).fill(0));
    for (const coordinate of outside.coordinates) expect(coordinate).toBeNaN();
    expect((await readFloat32(enhanced.buffers.depth))[checkIndex]).toBe(4);

    image.buffer.write(scene.image);
    intrinsics.buffer.write(cameras.intrinsics);
    sourcePixelOrigin.buffer.write(
      getGPUImagePlaneSweepDepthSourcePixelOriginValues(REFERENCE_WINDOW.sourcePixelOrigin)
    );

    // Change the resident reference and source poses together. Axial depth and photometric
    // alignment stay the same while the scene plane moves from X=2 to X=1.
    const shiftedPoses = cameras.extrinsics.slice();
    for (let view = 0; view < scene.cameras.length; view++) shiftedPoses[view * 12 + 11] = 3;
    extrinsics.buffer.write(shiftedPoses);
    submitGraph(device, compiled);
    const shifted = await readPoints();
    expect(shifted.validity[checkIndex]).toBe(1);
    expect(shifted.coordinates[3 * checkIndex]).toBeCloseTo(1, 6);
    expect((await readFloat32(enhanced.buffers.depth))[checkIndex]).toBe(4);
    extrinsics.buffer.write(cameras.extrinsics);

    image.buffer.write(new Float32Array(scene.image.length).fill(0.5));
    submitGraph(device, compiled);
    const tied = await readPoints();
    const selectedPlanes = await readUint32(enhanced.buffers.selectedPlane);
    const support = await readUint32(enhanced.buffers.support);
    expect([selectedPlanes[checkIndex], selectedPlanes[checkIndex + 1]]).toEqual([2, 0]);
    expect([support[checkIndex], support[checkIndex + 1]]).toEqual([2, 2]);
    expectPoint(tied, ...CHECK_PIXEL, 6);
    expectPoint(tied, CHECK_PIXEL[0] + 1, CHECK_PIXEL[1], 2);

    inputComplete.buffer.write(Uint32Array.of(0));
    submitGraph(device, compiled);
    const invalid = await readPoints();
    expect(await readUint32(enhanced.buffers.complete)).toEqual([0]);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) expectPoint(invalid, column, row);
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

async function runNamedPoints(
  device: Device,
  scene: PlaneSweepScene,
  window?: typeof REFERENCE_WINDOW
) {
  const {width, height} = scene;
  const calibration = packPlaneSweepCameras(scene.cameras);
  const operation = new GPUImagePlaneSweepDepthOperation({
    device,
    grid: {width, height},
    viewCount: scene.cameras.length,
    planeCount: scene.depths.length,
    minimumSupport: scene.minimumSupport,
    referenceImageWindow: window && {...window, sourcePixelOrigin: 'cropOrigin'},
    image: {values: 'image', validity: scene.mask ? 'mask' : undefined},
    intrinsics: 'intrinsics',
    extrinsics: 'extrinsics',
    parameters: 'parameters',
    output: {
      depth: 'depth',
      selectedPlane: 'selectedPlane',
      support: 'support',
      ambiguity: 'ambiguity',
      validity: 'validity',
      status: {complete: 'complete', approximation: 'approximation'},
      points: {positions: 'positions', pixelRows: 'pixelRows', validity: 'pointValidity'}
    }
  });
  return runOperationGraph(device, {
    inputs: {
      image: {format: 'float32', values: scene.image},
      intrinsics: {format: 'float32', values: calibration.intrinsics},
      extrinsics: {format: 'float32', values: calibration.extrinsics},
      parameters: {format: 'float32', values: getParameters(scene)},
      ...(scene.mask ? {mask: {format: 'uint32' as const, values: scene.mask}} : {}),
      ...(window
        ? {
            cropOrigin: {
              format: 'uint32' as const,
              values: getGPUImagePlaneSweepDepthSourcePixelOriginValues(window.sourcePixelOrigin)
            }
          }
        : {})
    },
    operations: [operation],
    outputs: [...SWEEP_OUTPUT_NAMES, 'positions', 'pixelRows', 'pointValidity']
  });
}

it('forwards the crop parameter view and original indices through the named operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rows = await runNamedPoints(device, makeCroppedPointScene(), REFERENCE_WINDOW);
  expect(rows['pixelRows'][19]).toBe(257);
  expect(rows['pointValidity'][19]).toBe(1);
  expect(rows['positions'][19 * 3]).toBeCloseTo(KNOWN_PLANE_X, 6);
  expect(rows['pixelRows'][18]).toBe(256);
  expect(rows['pointValidity'][18]).toBe(0);
  for (const coordinate of rows['positions'].slice(18 * 3, 19 * 3)) expect(coordinate).toBeNaN();
});

it.each([
  2 ** -20,
  2 ** -126
])('reports the point focal limit independently of the sweep at focal %s', async focalColumn => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 4;
  const height = 4;
  const camera: PlaneSweepCamera = {
    calibration: [
      [focalColumn, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ],
    rotation: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ],
    translation: [0, 0, 0]
  };
  const rows = await runNamedPoints(device, {
    width,
    height,
    cameras: [camera, {...camera, translation: [0, 1, 0]}],
    image: new Float32Array(width * height * 2).fill(0.5),
    depths: [8, 10],
    minimumSupport: 1,
    maximumError: 1
  });
  expect(Array.from(rows['pixelRows'])).toEqual(
    Array.from({length: width * height}, (_, index) => index)
  );
  expect(rows['complete'][0]).toBe(1);
  const pixel = width + 2;
  expect(rows['depth'][pixel]).toBe(8);
  expect(rows['selectedPlane'][pixel]).toBe(0);
  expect(rows['support'][pixel]).toBe(1);
  expect(rows['validity'][pixel]).toBe(1);
  const point = rows['positions'].slice(pixel * 3, pixel * 3 + 3);
  if (focalColumn === 2 ** -20) {
    expect(rows['pointValidity'][pixel]).toBe(1);
    expect(Math.abs(point[0] - 2 ** 24)).toBeLessThanOrEqual(8);
    expect(point[1]).toBeCloseTo(8, 5);
    expect(point[2]).toBeCloseTo(8, 5);
  } else {
    // Without the guard the mathematical X is 2^130, beyond the float32 range.
    expect(rows['pointValidity'][pixel]).toBe(0);
    for (const coordinate of point) expect(coordinate).toBeNaN();
  }
});
