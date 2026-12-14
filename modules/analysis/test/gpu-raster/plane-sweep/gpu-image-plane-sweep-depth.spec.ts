// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUImagePlaneSweepDepth,
  GPUImagePlaneSweepDepthOperation,
  getGPUImagePlaneSweepDepthParameterValues,
  type GPUImagePlaneSweepDepthProps
} from '../../../src/raster-analysis/multiview-depth/plane-sweep/index';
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
  makeCoincidentPlaneSweepPair,
  makeExtremePlaneSweepPair,
  makeNearRigidCoincidentPlaneSweepPair,
  makeNearRigidPlaneSweepRayPair,
  makePerspectivePlaneSweepPair,
  makePlaneSweepPixelBoundary,
  makePlaneSweepStrip,
  makePlaneSweepStripWithEarlyOccluder,
  packPlaneSweepCameras,
  renderPlaneSweepScene,
  scorePlaneSweepPixel,
  type PlaneSweepScene
} from './plane-sweep-depth-reference';

const UNRESOLVED_PIXEL = {
  depth: NaN,
  selectedPlane: 0xffffffff,
  support: 0,
  ambiguity: NaN,
  validity: 0
};

function expectPixel(
  actual: {
    depth: number;
    selectedPlane: number;
    support: number;
    ambiguity: number;
    validity: number;
  },
  expected: ReturnType<typeof scorePlaneSweepPixel>,
  label: string
) {
  expect(actual.selectedPlane, `${label} selected plane`).toBe(expected.selectedPlane);
  expect(actual.support, `${label} support`).toBe(expected.support);
  expect(actual.validity, `${label} validity`).toBe(expected.validity);
  if (expected.validity) {
    expect(Number.isFinite(actual.depth), `${label} finite depth`).toBe(true);
    expect(Number.isFinite(actual.ambiguity), `${label} finite ambiguity`).toBe(true);
    expect(Math.abs(actual.depth - expected.depth), `${label} depth`).toBeLessThanOrEqual(2e-6);
    expect(
      Math.abs(actual.ambiguity - expected.ambiguity),
      `${label} ambiguity`
    ).toBeLessThanOrEqual(2e-5);
  } else {
    expect(actual.depth, `${label} missing depth`).toBeNaN();
    expect(actual.ambiguity, `${label} missing ambiguity`).toBeNaN();
  }
}

function getParameters(scene: PlaneSweepScene) {
  return getGPUImagePlaneSweepDepthParameterValues({
    minimumDepth: scene.depths[0],
    maximumDepth: scene.depths[scene.depths.length - 1],
    maximumPhotometricError: scene.maximumError
  });
}

async function runPlaneSweepOperation(scene: PlaneSweepScene) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const calibration = packPlaneSweepCameras(scene.cameras);
  const operation = new GPUImagePlaneSweepDepthOperation({
    device,
    grid: {width: scene.width, height: scene.height},
    spatialContext: {coordinateSpace: 'planar', metric: 'native'},
    viewCount: scene.cameras.length,
    planeCount: scene.depths.length,
    minimumSupport: scene.minimumSupport,
    image: {values: 'luminance', validity: scene.mask ? 'mask' : undefined},
    prior: scene.prior ? {values: 'prior'} : undefined,
    intrinsics: 'intrinsics',
    extrinsics: 'extrinsics',
    parameters: 'parameters',
    output: {
      depth: 'depth',
      selectedPlane: 'selectedPlane',
      support: 'support',
      ambiguity: 'ambiguity',
      validity: 'validity',
      status: {complete: 'complete', approximation: 'approximation'}
    }
  });
  const rows = await runOperationGraph(device, {
    inputs: {
      luminance: {format: 'float32', values: scene.image},
      ...(scene.mask ? {mask: {format: 'uint32' as const, values: scene.mask}} : {}),
      ...(scene.prior ? {prior: {format: 'float32' as const, values: scene.prior}} : {}),
      intrinsics: {format: 'float32', values: calibration.intrinsics},
      extrinsics: {format: 'float32', values: calibration.extrinsics},
      parameters: {format: 'float32', values: getParameters(scene)}
    },
    operations: [operation],
    outputs: [
      'depth',
      'selectedPlane',
      'support',
      'ambiguity',
      'validity',
      'complete',
      'approximation'
    ]
  });
  return {
    status: [rows['complete'][0], rows['approximation'][0]],
    pixel: (column: number, row: number) => {
      const index = row * scene.width + column;
      return {
        depth: rows['depth'][index],
        selectedPlane: rows['selectedPlane'][index],
        support: rows['support'][index],
        ambiguity: rows['ambiguity'][index],
        validity: rows['validity'][index]
      };
    }
  };
}

it('matches calibrated world-space reprojection on fronto-parallel and tilted planes through graph replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  let serial = 0;
  const outerSentinel = 147;
  const front = renderPlaneSweepScene(0);
  const tilted = renderPlaneSweepScene(0.5);
  const {width, height} = front;
  const pixelCount = width * height;

  function importBuffer<Format extends 'float32' | 'uint32'>(buffer: Buffer, format: Format) {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `plane-sweep-buffer-${serial++}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {format, length: buffer.byteLength / 4 - 2, byteOffset: 4})
    };
  }
  function uploadFloat(values: Float32Array) {
    const padded = new Float32Array(values.length + 2).fill(outerSentinel);
    padded.set(values, 1);
    return importBuffer(createInputBuffer(graph.device, padded), 'float32');
  }
  function uploadUnsigned(values: Uint32Array) {
    const padded = new Uint32Array(values.length + 2).fill(outerSentinel);
    padded.set(values, 1);
    return importBuffer(createInputBuffer(graph.device, padded), 'uint32');
  }
  function output<Format extends 'float32' | 'uint32'>(format: Format, length: number) {
    const destination = importBuffer(createOutputBuffer(graph.device, length + 2), format);
    const initial =
      format === 'float32' ? new Float32Array(length + 2) : new Uint32Array(length + 2);
    destination.buffer.write(initial.fill(outerSentinel));
    return destination;
  }
  function asBand(id: string, values: GraphDataView<'float32'>, validity: GraphDataView<'uint32'>) {
    return {id, format: 'float32', storage: {kind: 'buffer', values}, validity} as const;
  }
  async function readWindow(buffer: Buffer, format: 'float32' | 'uint32') {
    const rows = await (format === 'float32' ? readFloat32(buffer) : readUint32(buffer));
    expect(rows[0], 'leading packed-view neighbor').toBe(outerSentinel);
    expect(rows[rows.length - 1], 'trailing packed-view neighbor').toBe(outerSentinel);
    return rows.slice(1, -1);
  }

  try {
    const calibration = packPlaneSweepCameras(front.cameras);
    const intrinsics = uploadFloat(calibration.intrinsics);
    const extrinsics = uploadFloat(calibration.extrinsics);
    const parameters = uploadFloat(getParameters(front));
    const luminance = uploadFloat(front.image);
    const mask = uploadUnsigned(front.mask!);
    const prior = uploadFloat(front.prior!);
    const priorMask = uploadUnsigned(front.priorMask!);
    const inputComplete = uploadUnsigned(Uint32Array.of(1));

    const depth = output('float32', pixelCount);
    const selectedPlane = output('uint32', pixelCount);
    const support = output('uint32', pixelCount);
    const ambiguity = output('float32', pixelCount);
    const validity = output('uint32', pixelCount);
    const complete = output('uint32', 1);
    const approximation = output('uint32', 1);
    const props: GPUImagePlaneSweepDepthProps = {
      device,
      grid: {width, height},
      viewCount: front.cameras.length,
      planeCount: front.depths.length,
      minimumSupport: front.minimumSupport,
      image: asBand('luminance', luminance.view, mask.view),
      prior: asBand('prior', prior.view, priorMask.view),
      intrinsics: intrinsics.view,
      extrinsics: extrinsics.view,
      parameters: parameters.view,
      inputStatus: {complete: inputComplete.view},
      output: {
        depth: depth.view,
        selectedPlane: selectedPlane.view,
        support: support.view,
        ambiguity: ambiguity.view,
        validity: validity.view,
        status: {complete: complete.view, approximation: approximation.view}
      }
    };
    graph.add(new GPUImagePlaneSweepDepth(props));
    compiled = graph.compile();
    async function readResult() {
      const [
        depthRows,
        planeRows,
        supportRows,
        ambiguityRows,
        validityRows,
        completeRows,
        approximationRows
      ] = await Promise.all([
        readWindow(depth.buffer, 'float32'),
        readWindow(selectedPlane.buffer, 'uint32'),
        readWindow(support.buffer, 'uint32'),
        readWindow(ambiguity.buffer, 'float32'),
        readWindow(validity.buffer, 'uint32'),
        readWindow(complete.buffer, 'uint32'),
        readWindow(approximation.buffer, 'uint32')
      ]);
      return {
        complete: completeRows[0],
        approximation: approximationRows[0],
        pixel: (index: number) => ({
          depth: depthRows[index],
          selectedPlane: planeRows[index],
          support: supportRows[index],
          ambiguity: ambiguityRows[index],
          validity: validityRows[index]
        })
      };
    }

    for (const scene of [front, tilted]) {
      luminance.buffer.write(scene.image, 4);
      submitGraph(device, compiled);
      const result = await readResult();
      expect([result.complete, result.approximation]).toEqual([1, 1]);
      for (const row of [7, 8, 9]) {
        for (const column of [5, 8, 11]) {
          expectPixel(
            result.pixel(row * width + column),
            scorePlaneSweepPixel(scene, column, row),
            `pixel ${column},${row}`
          );
        }
      }
      expectPixel(
        result.pixel(4 * width + 8),
        scorePlaneSweepPixel(scene, 8, 4),
        'masked reference'
      );
      const centerDepths = [5, 8, 11].map(column => result.pixel(8 * width + column).depth);
      expect(centerDepths).toEqual(scene === front ? [4, 4, 4] : [5, 4, 3]);
      expect(result.pixel(8 * width + 8).support).toBe(2);
    }

    luminance.buffer.write(new Float32Array(front.image.length).fill(0.5), 4);
    submitGraph(device, compiled);
    const tied = await readResult();
    const center = 8 * width + 8;
    expect(tied.pixel(center)).toEqual({
      depth: 6,
      selectedPlane: 4,
      support: 3,
      ambiguity: 1,
      validity: 1
    });
    priorMask.buffer.write(Uint32Array.of(0), 4 + center * 4);
    submitGraph(device, compiled);
    const maskedPrior = await readResult();
    expect(maskedPrior.pixel(center)).toEqual({
      depth: 2,
      selectedPlane: 0,
      support: 3,
      ambiguity: 1,
      validity: 1
    });

    // A source translated behind every swept plane supplies no support.
    luminance.buffer.write(tilted.image, 4);
    const behindCamera = calibration.extrinsics.slice();
    behindCamera[12 + 11] = -7;
    extrinsics.buffer.write(behindCamera, 4);
    submitGraph(device, compiled);
    const behind = await readResult();
    expect([behind.complete, behind.approximation]).toEqual([1, 1]);
    expectPixel(
      behind.pixel(center),
      {depth: NaN, selectedPlane: 0xffffffff, support: 0, ambiguity: NaN, validity: 0},
      'behind a source camera'
    );
    extrinsics.buffer.write(calibration.extrinsics, 4);

    luminance.buffer.write(front.image, 4);
    const shiftedRange = {...front, depths: [3, 4, 5, 6, 7]};
    parameters.buffer.write(getParameters(shiftedRange), 4);
    submitGraph(device, compiled);
    const shifted = await readResult();
    expectPixel(
      shifted.pixel(center),
      scorePlaneSweepPixel(shiftedRange, 8, 8),
      'shifted depth range'
    );
    expect(shifted.pixel(center).selectedPlane).toBe(1);
    parameters.buffer.write(getParameters(front), 4);

    const invalidReplays = [
      {
        label: 'non-increasing range',
        invalidate: () => parameters.buffer.write(Float32Array.of(6, 2, 0.1), 4),
        restore: () => parameters.buffer.write(getParameters(front), 4)
      },
      {
        label: 'repeated float32 planes',
        invalidate: () => parameters.buffer.write(Float32Array.of(1, 1 + 2 ** -23, 0.1), 4),
        restore: () => parameters.buffer.write(getParameters(front), 4)
      },
      {
        label: 'missing input certificate',
        invalidate: () => inputComplete.buffer.write(Uint32Array.of(0), 4),
        restore: () => inputComplete.buffer.write(Uint32Array.of(1), 4)
      },
      {
        label: 'invalid source calibration',
        invalidate: () => intrinsics.buffer.write(Float32Array.of(0), 4 + 9 * 4),
        restore: () => intrinsics.buffer.write(calibration.intrinsics, 4)
      },
      {
        label: 'zero baselines',
        invalidate: () => {
          const coincident = front.cameras.map(camera => ({
            ...camera,
            translation: [0, 0, 0] as const
          }));
          extrinsics.buffer.write(packPlaneSweepCameras(coincident).extrinsics, 4);
        },
        restore: () => extrinsics.buffer.write(calibration.extrinsics, 4)
      }
    ];
    for (const {label, invalidate, restore} of invalidReplays) {
      submitGraph(device, compiled);
      expect((await readResult()).pixel(center).validity, `valid before ${label}`).toBe(1);
      invalidate();
      submitGraph(device, compiled);
      const rejected = await readResult();
      expect([rejected.complete, rejected.approximation], label).toEqual([0, 0]);
      for (let index = 0; index < pixelCount; index++) {
        expectPixel(
          rejected.pixel(index),
          {depth: NaN, selectedPlane: 0xffffffff, support: 0, ambiguity: NaN, validity: 0},
          `${label} sample ${index}`
        );
      }
      restore();
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it.each([
  'masked interpolation boundary',
  'admissible first source occluder'
] as const)('matches exhaustive strip scoring through the named operation (%s)', async scenario => {
  const masked = scenario === 'masked interpolation boundary';
  const scene = masked ? makePlaneSweepStrip() : makePlaneSweepStripWithEarlyOccluder();
  if (masked) scene.mask![scene.width + 3] = 0;
  scene.prior = undefined;
  const result = await runPlaneSweepOperation(scene);
  expect(result.status).toEqual([1, 1]);
  for (let column = 0; column < scene.width; column++) {
    expectPixel(
      result.pixel(column, 0),
      scorePlaneSweepPixel(scene, column, 0),
      `strip column ${column}`
    );
  }
  const center = result.pixel(2, 0);
  expect(center.depth).toBe(2);
  expect(center.support).toBe(masked ? 2 : 3);
  // Averaging the first two admitted views would halve the gap to the distant plane.
  expect(center.ambiguity).toBeCloseTo(masked ? 0 : 15 / 16, 6);
});

it.each([
  {label: 'identical focal calibration', translation: 0, principalRow: 0, column: 1, validity: 1},
  {
    label: 'different vertical calibration',
    translation: 0,
    principalRow: 1,
    column: 1,
    validity: 1
  },
  {
    label: 'roundoff outside the image',
    translation: -(2 ** -28),
    principalRow: 0,
    column: 0,
    validity: 1
  },
  {
    label: 'genuinely fractional footprint',
    translation: -(2 ** -14),
    principalRow: 1,
    column: 1,
    validity: 0
  }
])('uses the right masked taps at a pixel boundary ($label)', async ({
  label,
  translation,
  principalRow,
  column,
  validity
}) => {
  const scene = makePlaneSweepPixelBoundary(translation, principalRow, column);
  const result = await runPlaneSweepOperation(scene);
  expect(result.status).toEqual([1, 1]);
  const pixel = result.pixel(column, 0);
  expectPixel(pixel, scorePlaneSweepPixel(scene, column, 0), label);
  expect(pixel.validity).toBe(validity);
});

it('uses a positive nonunit source denominator and inverts the reference skew', async () => {
  const scene = makePerspectivePlaneSweepPair();
  const result = await runPlaneSweepOperation(scene);
  expect(result.status).toEqual([1, 1]);
  const pixel = result.pixel(4, 2);
  expectPixel(pixel, scorePlaneSweepPixel(scene, 4, 2), 'skewed reference and Z translation');
  // The wrong mappings land at (4, 4) without the divide or (4, 2) without inverse skew.
  expect(pixel).toEqual({depth: 2, selectedPlane: 1, support: 1, ambiguity: 0, validity: 1});
});

it.each([
  0,
  2 ** -23
])('withholds depth from rotated translated poses with translation difference %s', async difference => {
  const scene = makeCoincidentPlaneSweepPair(difference);
  const result = await runPlaneSweepOperation(scene);
  expect(result.status).toEqual([0, 0]);
  expectPixel(result.pixel(2, 2), UNRESOLVED_PIXEL, 'coincident cameras with a valid prior');
});

it('withholds the sweep for accepted near-rigid poses with the same world center', async () => {
  const scene = makeNearRigidCoincidentPlaneSweepPair();
  const result = await runPlaneSweepOperation(scene);
  // The x translation is -64 times the first diagonal element for each pose.
  expect(result.status).toEqual([0, 0]);
  expectPixel(result.pixel(2, 2), UNRESOLVED_PIXEL, 'shared world center at x = 64');
});

it('uses the actual inverse reference pose in a successful warp with a nonzero baseline', async () => {
  const scene = makeNearRigidPlaneSweepRayPair();
  const result = await runPlaneSweepOperation(scene);
  expect(result.status).toEqual([1, 1]);
  // With the transpose the source column is (1 + 2^-12)^2 and needs masked column 2.
  const expected = {depth: 1, selectedPlane: 0, support: 1, ambiguity: 0, validity: 1};
  expectPixel(result.pixel(1, 0), expected, 'horizontal scale cancellation');
});

it('withholds a sweep when float32 rounding repeats an interior plane', async () => {
  const depths = [1, 1 + 2 ** -24, 1 + 2 ** -23];
  expect(depths.map(Math.fround)).toEqual([1, 1, 1 + 2 ** -23]);
  const scene = {...makePlaneSweepPixelBoundary(0, 0), depths};
  expect(scorePlaneSweepPixel(scene, 1, 0).validity).toBe(1);
  const result = await runPlaneSweepOperation(scene);
  expect(result.status).toEqual([0, 0]);
  expectPixel(result.pixel(1, 0), UNRESOLVED_PIXEL, 'repeated interior plane');
});

it('withholds a sweep when projected translation divided by minimum depth exceeds float32', async () => {
  const scene = makeExtremePlaneSweepPair();
  expect(scorePlaneSweepPixel(scene, 0, 0).validity).toBe(1);
  const result = await runPlaneSweepOperation(scene);
  expect(result.status).toEqual([0, 0]);
  expectPixel(
    result.pixel(0, 0),
    UNRESOLVED_PIXEL,
    'translation projection outside numerical range'
  );
});
