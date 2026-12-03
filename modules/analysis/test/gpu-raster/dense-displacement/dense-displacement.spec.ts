// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  DENSE_DISPLACEMENT_PARAMETER_COUNT,
  GPURasterDenseDisplacement,
  getGPURasterDenseDisplacementParameterValues
} from '../../../src/raster-analysis/dense-displacement/index';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  DISPLACEMENT_TEST_AFFINE,
  makeAnisotropicScene,
  makeEncodedQuadraticScene,
  makeFlatRegionScene,
  makeFractionalNoDataScene,
  makeNearParallelScene,
  makeQuadraticScene,
  makeReplayScene,
  makeRotationScene,
  makeSubpixelScene,
  makeTranslationScene
} from './dense-displacement-fixtures';
import {SCIKIT_IMAGE_ROTATION} from './dense-displacement-scikit-image-fixture';
import {
  computeDenseDisplacementReference,
  type DenseDisplacementReferenceOptions
} from './dense-displacement-reference';

type Samples = Float32Array | Uint32Array | Int32Array;

type Scene = Omit<DenseDisplacementReferenceOptions, 'reference' | 'moving'> & {
  reference: Samples;
  moving: Samples;
  referenceValidity?: Uint32Array;
  movingNoDataValue?: number;
  movingValidity?: Uint32Array;
  calibrationOffset?: number;
  referenceCalibrationOffset?: number;
};

function createFlowHarness(device: Device, scene: Scene) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const {width, height} = scene;
  const cellCount = width * height;
  const affine = scene.affine ?? DISPLACEMENT_TEST_AFFINE;
  const parameters = new GPUParameterBuffer(device, {
    id: 'flow-parameters',
    format: 'float32',
    length: DENSE_DISPLACEMENT_PARAMETER_COUNT,
    values: getGPURasterDenseDisplacementParameterValues({tolerance: scene.tolerance, affine})
  });
  try {
    const reference = createInputBuffer(device, scene.reference);
    buffers.push(reference);
    const moving = createInputBuffer(device, scene.moving);
    buffers.push(moving);

    const pixelDisplacement = allocate(2 * cellCount + 2);
    // A nonzero output view offset exercises the flat float32 component addressing of x2.
    pixelDisplacement.write(new Float32Array([708, 709]));
    const worldDisplacement = allocate(2 * cellCount);
    const confidence = allocate(cellCount);
    const validity = allocate(cellCount);
    const iterationCount = allocate(1);
    const iterationLimitReached = allocate(1);
    const converged = allocate(1);
    graph.add(
      new GPURasterDenseDisplacement({
        grid: {width, height, affine, pixelInterpretation: 'area'},
        reference: createBand('reference', reference, scene.reference, scene.referenceValidity),
        moving: createBand(
          'moving',
          moving,
          scene.moving,
          scene.movingValidity,
          scene.movingNoDataValue
        ),
        radius: scene.radius,
        gaussian: scene.gaussian,
        prefilter: scene.prefilter,
        maximumIterations: scene.maximumIterations,
        maximumPyramidLevels: scene.maximumPyramidLevels,
        parameters: parameters.importToGraph(graph),
        output: {
          pixelDisplacement: importView(
            'pixel-displacement',
            pixelDisplacement,
            'float32x2',
            cellCount,
            8
          ),
          worldDisplacement: importView(
            'world-displacement',
            worldDisplacement,
            'float32x2',
            cellCount
          ),
          confidence: importView('confidence', confidence, 'float32', cellCount),
          validity: importView('validity', validity, 'uint32', cellCount),
          status: {
            iterationCount: importView('iteration-count', iterationCount, 'uint32', 1),
            iterationLimitReached: importView(
              'iteration-limit',
              iterationLimitReached,
              'uint32',
              1
            ),
            converged: importView('converged', converged, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      async run() {
        submitGraph(device, compiled);
        const [
          pixelValues,
          worldValues,
          confidenceValues,
          validityValues,
          count,
          limit,
          convergence
        ] = await Promise.all([
          readFloat32(pixelDisplacement),
          readFloat32(worldDisplacement),
          readFloat32(confidence),
          readUint32(validity),
          readUint32(iterationCount),
          readUint32(iterationLimitReached),
          readUint32(converged)
        ]);
        expect(pixelValues.slice(0, 2)).toEqual([708, 709]);
        return {
          pixelDisplacement: pixelValues.slice(2),
          worldDisplacement: worldValues,
          confidence: confidenceValues,
          validity: validityValues,
          iterationCount: count[0],
          iterationLimitReached: limit[0],
          converged: convergence[0]
        };
      },
      updateMoving(values: Float32Array) {
        moving.write(values);
      },
      updateParameters(tolerance: number, nextAffine = affine) {
        parameters.write(
          getGPURasterDenseDisplacementParameterValues({tolerance, affine: nextAffine})
        );
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          parameters.destroy();
          for (const buffer of buffers) buffer.destroy();
        }
      }
    };
  } catch (error) {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }

  function createBand(
    id: string,
    buffer: Buffer,
    samples: Samples,
    mask?: Uint32Array,
    noDataValue?: number
  ): GPURasterBufferBand {
    let validity;
    if (mask) {
      const maskBuffer = createInputBuffer(device, mask);
      buffers.push(maskBuffer);
      validity = importView(`${id}-mask`, maskBuffer, 'uint32', cellCount);
    }
    const offset =
      id === 'reference'
        ? (scene.referenceCalibrationOffset ?? scene.calibrationOffset)
        : scene.calibrationOffset;
    const metadata = {id, validity, noDataValue, offset};
    if (samples instanceof Uint32Array) {
      return {
        ...metadata,
        format: 'uint32',
        storage: {kind: 'buffer', values: importView(id, buffer, 'uint32', cellCount)}
      };
    }
    if (samples instanceof Int32Array) {
      return {
        ...metadata,
        format: 'sint32',
        storage: {kind: 'buffer', values: importView(id, buffer, 'sint32', cellCount)}
      };
    }
    return {
      ...metadata,
      format: 'float32',
      storage: {kind: 'buffer', values: importView(id, buffer, 'float32', cellCount)}
    };
  }

  function allocate(wordCount: number): Buffer {
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    return buffer;
  }

  function importView<Format extends 'float32' | 'float32x2' | 'uint32' | 'sint32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number,
    byteOffset = 0
  ) {
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset});
  }
}

type Observed = Awaited<ReturnType<ReturnType<typeof createFlowHarness>['run']>>;
type Expected = ReturnType<typeof computeDenseDisplacementReference>;

function checkStatus(actual: Observed, expected: Expected) {
  expect(actual.iterationCount).toBe(expected.iterationCount);
  expect(actual.iterationLimitReached).toBe(expected.iterationLimitReached);
  expect(actual.converged).toBe(1 - expected.iterationLimitReached);
}

function expectNear(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

function compareCell(actual: Observed, expected: Expected, cell: number, pixelTolerance: number) {
  expect(actual.validity[cell]).toBe(expected.validity[cell]);
  for (const word of [2 * cell, 2 * cell + 1]) {
    if (expected.validity[cell] === 0) {
      expect(actual.pixelDisplacement[word]).toBeNaN();
      expect(actual.worldDisplacement[word]).toBeNaN();
    } else {
      expectNear(actual.pixelDisplacement[word], expected.pixelDisplacement[word], pixelTolerance);
      // For the fixture affine, the maximum absolute row sum of the linear part is 3.4.
      expectNear(
        actual.worldDisplacement[word],
        expected.worldDisplacement[word],
        3.4 * pixelTolerance + 1e-6
      );
    }
  }
  expectNear(
    actual.confidence[cell],
    expected.confidence[cell],
    Math.max(2e-6, 0.03 * expected.confidence[cell])
  );
}

it.each([
  {name: 'Gaussian-window subpixel translation with median prefilter', scene: makeSubpixelScene()},
  {
    name: 'uniform-window multi-pixel translation on an odd-sized pyramid',
    scene: makeTranslationScene()
  }
])('recovers $name', async ({scene}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const expected = computeDenseDisplacementReference(scene);
  const harness = createFlowHarness(device, scene);
  try {
    const actual = await harness.run();
    checkStatus(actual, expected);
    expect(actual.validity.every(value => value === 1)).toBe(true);
    // Compare interior samples only. Repeated clamped edges are underconstrained and can steer the
    // solver to different minima after float64 vs float32 warp/normal-matrix rounding.
    for (const [rowFraction, columnFraction] of [
      [0.4, 0.4],
      [0.5, 0.55],
      [0.6, 0.62]
    ]) {
      const cell =
        Math.floor(scene.height * rowFraction) * scene.width +
        Math.floor(scene.width * columnFraction);
      compareCell(actual, expected, cell, 0.035);
      expectNear(actual.pixelDisplacement[cell * 2], scene.rowShift, 0.12);
      expectNear(actual.pixelDisplacement[cell * 2 + 1], scene.columnShift, 0.12);
    }
  } finally {
    harness.destroy();
  }
});

it('uses coarse-level estimates before the finest update under a one-warp budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {...makeTranslationScene(), maximumIterations: 1};
  const expected = computeDenseDisplacementReference(scene);
  const single = computeDenseDisplacementReference({...scene, maximumPyramidLevels: 1});
  const cell = 26 * scene.width + 31;
  const error = (values: ArrayLike<number>) =>
    Math.hypot(values[2 * cell] - scene.rowShift, values[2 * cell + 1] - scene.columnShift);
  const harness = createFlowHarness(device, scene);
  try {
    const actual = await harness.run();
    checkStatus(actual, expected);
    expect(actual.iterationCount).toBe(3);
    expect(actual.iterationLimitReached).toBe(1);
    compareCell(actual, expected, cell, 0.035);
    expect(error(actual.pixelDisplacement)).toBeLessThan(error(single.pixelDisplacement) / 2);
  } finally {
    harness.destroy();
  }
});

it('resolves a spatially varying rotation and distinguishes a low-confidence flat patch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rotation = makeRotationScene();
  const rotationHarness = createFlowHarness(device, rotation);
  try {
    const expected = computeDenseDisplacementReference(rotation);
    const actual = await rotationHarness.run();
    checkStatus(actual, expected);
    for (const [row, column] of [
      [12, 14],
      [36, 37],
      [15, 38]
    ]) {
      const cell = row * rotation.width + column;
      const [rowShift, columnShift] = rotation.displacement(row, column);
      compareCell(actual, expected, cell, 0.035);
      expectNear(actual.pixelDisplacement[2 * cell], rowShift, 0.31);
      expectNear(actual.pixelDisplacement[2 * cell + 1], columnShift, 0.31);
    }
  } finally {
    rotationHarness.destroy();
  }

  const flat = makeFlatRegionScene();
  const flatHarness = createFlowHarness(device, flat);
  try {
    const expected = computeDenseDisplacementReference(flat);
    const actual = await flatHarness.run();
    checkStatus(actual, expected);
    compareCell(actual, expected, flat.flatIndex, 1e-6);
    compareCell(actual, expected, flat.texturedIndex, 0.035);
    expect(actual.confidence[flat.flatIndex]).toBe(0);
    expect(actual.confidence[flat.texturedIndex]).toBeGreaterThan(0.0001);
  } finally {
    flatHarness.destroy();
  }
});

it('publishes zero-budget flow, honoring the band mask, raw no-data and NaN', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const reference = Float32Array.from(
    {length: 25},
    (_, index) => 0.5 * (Math.floor(index / 5) - 2) ** 2 + ((index % 5) - 2) ** 2
  );
  const moving = reference.slice();
  const referenceValidity = new Uint32Array(25).fill(1);
  referenceValidity[0] = 0;
  moving[4] = -9999;
  moving[20] = NaN;
  const scene = {
    width: 5,
    height: 5,
    reference,
    moving,
    referenceValidity,
    movingNoDataValue: -9999,
    radius: 1,
    maximumIterations: 0
  };
  const oracleReference = reference.slice();
  oracleReference[0] = NaN;
  const oracleMoving = moving.slice();
  oracleMoving[4] = NaN;
  const expected = computeDenseDisplacementReference({
    ...scene,
    reference: oracleReference,
    moving: oracleMoving
  });
  const harness = createFlowHarness(device, scene);
  try {
    const actual = await harness.run();
    checkStatus(actual, expected);
    expect(actual.iterationLimitReached).toBe(1);
    expect(actual.iterationCount).toBe(0);
    expect(actual.validity[1]).toBe(1);
    for (let cell = 0; cell < 25; cell++) compareCell(actual, expected, cell, 1e-6);
    expectNear(actual.confidence[12], 2 / 3, 1e-6);
  } finally {
    harness.destroy();
  }
});

it('gates work and rewrites outputs when the same compiled graph is replayed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeReplayScene();
  const harness = createFlowHarness(device, scene);
  const cell = scene.offCenterCell;
  try {
    const loose = await harness.run();
    checkStatus(loose, computeDenseDisplacementReference(scene));
    expect(loose.iterationCount).toBe(1);
    expect(Math.abs(loose.pixelDisplacement[2 * cell + 1])).toBeGreaterThan(0.005);

    const largerAffine = [4, 1.5, 1e8, -0.8, -6, -2e8] as const;
    harness.updateParameters(scene.tolerance, largerAffine);
    const resized = await harness.run();
    expect(resized.pixelDisplacement).toEqual(loose.pixelDisplacement);
    expect(resized.confidence).toEqual(loose.confidence);
    expect(resized.validity).toEqual(loose.validity);
    checkStatus(resized, computeDenseDisplacementReference(scene));
    for (const word of [2 * cell, 2 * cell + 1]) {
      expectNear(resized.worldDisplacement[word], 2 * loose.worldDisplacement[word], 1e-6);
    }

    harness.updateParameters(0);
    const strict = await harness.run();
    checkStatus(strict, computeDenseDisplacementReference({...scene, tolerance: 0}));
    expect(strict.iterationCount).toBe(3);
    expect(strict.iterationLimitReached).toBe(1);

    harness.updateMoving(scene.reference);
    const identical = await harness.run();
    checkStatus(
      identical,
      computeDenseDisplacementReference({...scene, moving: scene.reference, tolerance: 0})
    );
    expect(identical.iterationCount).toBe(1);
    expect(identical.pixelDisplacement.every(value => value === 0)).toBe(true);
  } finally {
    harness.destroy();
  }
});

it('recovers the hand-derived one-pixel solution with unequal gradient strengths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeAnisotropicScene();
  const expected = computeDenseDisplacementReference(scene);
  const harness = createFlowHarness(device, scene);
  try {
    const actual = await harness.run();
    checkStatus(actual, expected);
    compareCell(actual, expected, 12, 0.002);
    expectNear(actual.pixelDisplacement[24], 0, 0.002);
    expectNear(actual.pixelDisplacement[25], 1, 1e-5);
  } finally {
    harness.destroy();
  }
});

it.each([
  0,
  2 ** 28
])('resolves one pixel from nearly parallel gradients with baseline %s', async offset => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeNearParallelScene();
  const harness = createFlowHarness(
    device,
    offset === 0
      ? scene
      : {
          ...scene,
          reference: scene.moving,
          calibrationOffset: offset,
          referenceCalibrationOffset: offset + 1
        }
  );
  try {
    const actual = await harness.run();
    expect(actual.validity[12]).toBe(1);
    expectNear(actual.pixelDisplacement[24], 0, 0.002);
    expectNear(actual.pixelDisplacement[25], 1, 0.002);
  } finally {
    harness.destroy();
  }
});

it('preserves subpixel motion and confidence after a common float calibration offset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeSubpixelScene();
  const expected = computeDenseDisplacementReference(scene);
  const harness = createFlowHarness(device, {...scene, calibrationOffset: 2 ** 28});
  try {
    const actual = await harness.run();
    checkStatus(actual, expected);
    const cell = 14 * scene.width + 17;
    compareCell(actual, expected, cell, 0.035);
    expect(actual.confidence[cell]).toBeGreaterThan(0.0001);
    expectNear(actual.pixelDisplacement[2 * cell + 1], scene.columnShift, 0.12);
  } finally {
    harness.destroy();
  }
});

it('preserves calibrated texture through native integer subtraction before float conversion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {scene, encoded, offset} = makeEncodedQuadraticScene();
  const signed = Int32Array.from(scene.reference, value => value + offset);
  const expected = computeDenseDisplacementReference(scene);
  for (const input of [
    scene,
    {...scene, reference: encoded, moving: encoded, calibrationOffset: offset},
    {...scene, reference: signed, moving: signed, calibrationOffset: -offset},
    ...[Uint32Array, Int32Array].map(IntegerArray => {
      const samples = new IntegerArray(Array.from(scene.reference, value => 2 ** 30 + value));
      // The first raw word is not a usable intensity origin.
      samples[0] = 0;
      const referenceValidity = new Uint32Array(samples.length).fill(1);
      referenceValidity[0] = 0;
      return {
        ...scene,
        reference: samples,
        moving: samples,
        referenceValidity,
        movingNoDataValue: 0
      };
    })
  ]) {
    const harness = createFlowHarness(device, input);
    try {
      const actual = await harness.run();
      checkStatus(actual, expected);
      compareCell(actual, expected, 12, 1e-6);
      expectNear(actual.confidence[12], 8 / 3, 2e-6);
    } finally {
      harness.destroy();
    }
  }
});

it('retains representable confidence when gradient or residual products would overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {scene: makeQuadraticScene(1.1e19), expected: (2 * 1.1e19 ** 2) / 3},
    {
      scene: {...makeQuadraticScene(1e10), reference: new Float32Array(25).fill(2e30)},
      expected: 2e20 / 3
    },
    {scene: makeQuadraticScene(1.1e20), expected: 3.4028234663852886e38}
  ];
  for (const {scene, expected} of cases) {
    const harness = createFlowHarness(device, scene);
    try {
      const actual = await harness.run();
      expect(actual.validity[12]).toBe(1);
      expectNear(actual.confidence[12], expected, 2e-5 * expected);
    } finally {
      harness.destroy();
    }
  }
});

it('matches pinned scikit-image float64 rotation at odd pyramid sizes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {...makeRotationScene(), maximumIterations: 1};
  const harness = createFlowHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(actual.iterationCount).toBe(2);
    for (const [row, column, rowShift, columnShift] of SCIKIT_IMAGE_ROTATION) {
      const address = 2 * (row * scene.width + column);
      expectNear(actual.pixelDisplacement[address], rowShift, 0.004);
      expectNear(actual.pixelDisplacement[address + 1], columnShift, 0.004);
    }
  } finally {
    harness.destroy();
  }
});

it.each([
  {affine: [1e38, 0, 0, 0, 1, 0] as const, cancellation: false},
  {affine: [1e38, 1e38, 0, 0, 1, 0] as const, cancellation: true}
])('invalidates overflowing affine products (cancellation=$cancellation)', async ({
  affine,
  cancellation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {...makeTranslationScene(), affine};
  const cell = 26 * scene.width + 31;
  const expected = computeDenseDisplacementReference(scene);
  const harness = createFlowHarness(device, scene);
  try {
    const actual = await harness.run();
    expect(expected.validity[cell]).toBe(Number(cancellation));
    expect(actual.validity[cell]).toBe(0);
    for (const word of [2 * cell, 2 * cell + 1]) {
      expect(actual.pixelDisplacement[word]).toBeNaN();
      expect(actual.worldDisplacement[word]).toBeNaN();
    }
    expect(actual.confidence[cell]).toBe(0);
  } finally {
    harness.destroy();
  }
});

it('invalidates a pyramid frame before certifying convergence when Gaussian tap sums may overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeTranslationScene();
  const reference = scene.reference.map(value => 2.5e38 + value * 1e37);
  const harness = createFlowHarness(device, {...scene, reference, moving: reference});
  try {
    const actual = await harness.run();
    expect(actual.converged).toBe(0);
    expect(actual.validity.every(value => value === 0)).toBe(true);
    expect(actual.pixelDisplacement.every(Number.isNaN)).toBe(true);
    expect(actual.worldDisplacement.every(Number.isNaN)).toBe(true);
    expect(actual.confidence.every(value => value === 0)).toBe(true);
  } finally {
    harness.destroy();
  }
});

it('invalidates a missing positive-weight warp corner and ignores the same zero-weight corner', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {scene, oracleMoving, hole, neighbor} = makeFractionalNoDataScene();
  for (const maximumIterations of [1, 0]) {
    const input = {...scene, maximumIterations};
    const expected = computeDenseDisplacementReference({...input, moving: oracleMoving});
    const harness = createFlowHarness(device, input);
    try {
      const actual = await harness.run();
      compareCell(actual, expected, neighbor, 1e-6);
      expect(actual.validity[neighbor]).toBe(maximumIterations === 0 ? 1 : 0);
      if (maximumIterations === 0) {
        expect(actual.validity[hole]).toBe(0);
      } else {
        expect(actual.confidence[neighbor]).toBe(0);
      }
    } finally {
      harness.destroy();
    }
  }
});
