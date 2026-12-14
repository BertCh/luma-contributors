// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUImageGeometryEstimate,
  GPUImageGeometryEstimateOperation,
  getImageGeometryWeightLayout,
  type GPUImageGeometryEstimateProps,
  type ImageGeometryWeightLayout
} from '../../../src/raster-analysis/image-geometry';
import {resolveImageGeometryProps} from '../../../src/raster-analysis/image-geometry/gpu-image-geometry-estimate';
import {getImageGeometryTiledAttention} from '../../../src/raster-analysis/image-geometry/image-geometry-attention';
import {
  getImageGeometryCameraKernel,
  IMAGE_GEOMETRY_CAMERA_COARSE_PROBES,
  IMAGE_GEOMETRY_CAMERA_WORDS,
  IMAGE_GEOMETRY_CAMERA_SAMPLE_COUNT,
  IMAGE_GEOMETRY_CAMERA_SAMPLE_WORDS,
  IMAGE_GEOMETRY_DEFAULT_ITERATIONS
} from '../../../src/raster-analysis/image-geometry/image-geometry-camera';
import {
  getImageGeometryConvolutionKernel,
  getImageGeometryNormalPublicationKernel,
  getImageGeometryPointPublicationKernel,
  IMAGE_GEOMETRY_WORKGROUP_SIZE
} from '../../../src/raster-analysis/image-geometry/image-geometry-kernels';
import {createImageGeometryNodes} from '../../../src/raster-analysis/image-geometry/image-geometry-nodes';
import {getImageGeometryElementCount} from '../../../src/raster-analysis/image-geometry/image-geometry-parameters';
import {DEPTH_GELU_WGSL} from '../../../src/raster-analysis/monocular-depth/monocular-depth-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import checkpoint from './checkpoint-expected.json';
import synthetic from './synthetic-expected.json';
import {
  band,
  createImage,
  decodeFloats,
  SYNTHETIC_GEOMETRY_MODEL,
  SYNTHETIC_SHARD_BYTES
} from './image-geometry-test-data';
import {
  createHarness,
  imageGeometryFixtureURL,
  loadCheckpoint,
  outputViews
} from './image-geometry-test-harness';

type Fixture = Pick<typeof synthetic, 'width' | 'height' | 'tokenBudget' | 'outputs'> & {
  stages: Record<string, string>;
};

function expectClose(
  name: string,
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  absoluteTolerance: number,
  relativeTolerance: number
) {
  expect(actual.length, name).toBe(expected.length);
  let largestError = 0;
  let largestIndex = 0;
  for (let index = 0; index < expected.length; index++) {
    const target = expected[index];
    const value = actual[index];
    if (Number.isNaN(target) && Number.isNaN(value)) continue;
    const error =
      Number.isFinite(target) && Number.isFinite(value)
        ? Math.abs(value - target) / (absoluteTolerance + relativeTolerance * Math.abs(target))
        : Infinity;
    if (error > largestError) {
      largestError = error;
      largestIndex = index;
    }
  }
  expect(
    largestError,
    `${name}[${largestIndex}]: GPU ${actual[largestIndex]}, expected ${expected[largestIndex]}`
  ).toBeLessThanOrEqual(1);
}

async function runModel(
  device: Device,
  fixture: Fixture,
  layout: ImageGeometryWeightLayout,
  loadShard: (index: number) => Promise<Float32Array>,
  model?: GPUImageGeometryEstimateProps['model'],
  compare = {stages: 8e-5, camera: 0.002, output: 0.002, fov: 0.025},
  replayMask = false,
  executionMode: GPUImageGeometryEstimateProps['executionMode'] = 'reference'
) {
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const {width, height, tokenBudget, stages, outputs} = fixture;
    const rgb = createImage(width, height);
    const [red, green, blue] = rgb.map(data => harness.floats(data).view);
    const inputMask = replayMask
      ? harness.mask(new Uint32Array(width * height).fill(1))
      : undefined;
    const buffers = [];
    for (const [index, length] of layout.bufferLengths.entries()) {
      const data = await loadShard(index);
      expect(data.length).toBe(length);
      buffers.push(harness.floats(data).view);
    }
    const props: GPUImageGeometryEstimateProps = {
      device,
      grid: {width, height},
      tokenBudget,
      model,
      executionMode,
      image: [band(red, inputMask?.view), band(green), band(blue)],
      weights: {layout, buffers},
      output: outputViews(harness, width * height)
    };
    const publicContributor = new GPUImageGeometryEstimate(props);
    if (model) {
      expect(
        publicContributor.peakActivationByteLength + publicContributor.weightByteLength
      ).toBeLessThan(8 * 1024 ** 2);
    }
    const plan = resolveImageGeometryProps(props);
    const observed: string[] = [];
    harness.graph.add({
      getCommandNodes(graph) {
        return createImageGeometryNodes(graph, plan, (name, source) => {
          if (!Object.hasOwn(stages, name)) return [];
          observed.push(name);
          const capture = harness.output(name, 'float32', source.length);
          return [
            createWGSLKernelNode(graph, {
              id: `observe-${name}`,
              operation: 'ObserveImageGeometryStage',
              invocationCount: source.length,
              bindings: [
                getWGSLKernelBinding('source', source),
                getWGSLKernelBinding('capture', capture, 'read_write')
              ],
              body: 'capture[captureOffset + index] = source[sourceOffset + index];'
            })
          ];
        });
      }
    });
    compiled = harness.graph.compile();
    if (model) {
      expect(compiled.stats.physicalTransientResourceBytes).toBeLessThan(8 * 1024 ** 2);
    }
    submitGraph(device, compiled, undefined);
    expect(observed.sort()).toEqual(Object.keys(stages).sort());
    for (const [name, expected] of Object.entries(stages)) {
      expectClose(
        name,
        await harness.read(name),
        decodeFloats(expected),
        name === 'camera-fit' ? compare.camera : compare.stages,
        3e-4
      );
    }
    for (const [name, expected] of Object.entries(outputs)) {
      const actual = await harness.read(name);
      if (typeof expected === 'string') {
        expectClose(
          name,
          actual,
          decodeFloats(expected),
          name === 'fieldOfView' ? compare.fov : compare.output,
          3e-4
        );
      } else {
        expect(actual, name).toEqual(expected);
      }
    }
    if (inputMask) {
      const maskedPixel = rgb[0].findIndex(value => value === 0);
      expect(maskedPixel).toBeGreaterThanOrEqual(0);
      const affinePoints = await harness.read('affine-points');
      expect((await harness.read('camera-fit'))[5]).toBeGreaterThan(0);
      const maskByteOffset = maskedPixel * Uint32Array.BYTES_PER_ELEMENT;
      inputMask.buffer.write(new Uint32Array([0]), maskByteOffset);
      submitGraph(device, compiled, undefined);
      expect(await harness.read('affine-points')).toEqual(affinePoints);
      expect(await harness.read('camera-fit')).toEqual(
        new Array(IMAGE_GEOMETRY_CAMERA_WORDS).fill(0)
      );
      for (const status of [
        'complete',
        'approximation',
        'converged',
        'iterationLimitReached',
        'iterationCount',
        'cameraBoundary'
      ]) {
        expect(await harness.read(status), status).toEqual([0]);
      }
      expect(await harness.read('validity')).toEqual(new Array(width * height).fill(0));
      expect(await harness.read('normals')).toEqual(new Array(width * height * 3).fill(0));
      for (const name of ['depth', 'fieldOfView', 'pointMap']) {
        expect((await harness.read(name)).every(Number.isNaN), name).toBe(true);
      }
      inputMask.buffer.write(new Uint32Array([1]), maskByteOffset);
      submitGraph(device, compiled, undefined);
      expect(await harness.read('complete')).toEqual([1]);
      expect(await harness.read('validity')).toEqual(outputs.validity);
      expect(await harness.read('iterationCount')).toEqual(outputs.iterationCount);
    }
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}

it.each([
  'reference',
  'optimized'
] as const)('matches independent float64 NumPy through all stages and masked replay in %s mode', async executionMode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await runModel(
    device,
    synthetic,
    getImageGeometryWeightLayout(SYNTHETIC_GEOMETRY_MODEL, SYNTHETIC_SHARD_BYTES),
    async index => decodeFloats(synthetic.shards[index]),
    SYNTHETIC_GEOMETRY_MODEL,
    undefined,
    true,
    executionMode
  );
}, 120_000);

it('recovers a known focal length and positive shift while excluding a masked outlier, then rejects constant depth', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  const {maskedPoints, mask, constantDepthCamera} = synthetic.handChecks;
  const points = Float32Array.from({length: mask.length * 4}, (_, index) => {
    const pixel = Math.floor(index / 4);
    const component = index % 4;
    return component === 3
      ? mask[pixel]
        ? MASK_JUST_ABOVE
        : MASK_JUST_BELOW
      : maskedPoints[pixel * 3 + component];
  });
  try {
    const {view, buffer} = harness.floats(points);
    addCameraFit(harness, 3, 2, view);
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    expectClose(
      'analytic camera',
      await harness.read('camera'),
      synthetic.handChecks.camera,
      2e-4,
      2e-4
    );
    for (let index = 2; index < points.length; index += 4) points[index] = 1;
    buffer.write(points);
    submitGraph(device, compiled, undefined);
    expect(await harness.read('camera')).toEqual(constantDepthCamera);
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

const MASK_JUST_BELOW = new Float32Array(Uint32Array.of(0x33c00000).buffer)[0];
const MASK_JUST_ABOVE = new Float32Array(Uint32Array.of(0x33c00001).buffer)[0];

function analyticPoints(
  width: number,
  height: number,
  focal: number,
  shift: number,
  depths: (column: number, row: number) => number,
  maskLogit = (_column: number) => 1
) {
  const points = new Float32Array(width * height * 4);
  const diagonal = Math.hypot(width, height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const depth = depths(column, row);
      const logit = maskLogit(column);
      const base = (row * width + column) * 4;
      points[base] = (((2 * column + 1 - width) / diagonal) * (depth + shift)) / focal;
      points[base + 1] = (((2 * row + 1 - height) / diagonal) * (depth + shift)) / focal;
      points[base + 2] = depth;
      points[base + 3] = logit;
    }
  }
  return points;
}

function addCameraFit(
  harness: ReturnType<typeof createHarness>,
  width: number,
  height: number,
  points: GraphDataView<'float32'>,
  maximumIterations = IMAGE_GEOMETRY_DEFAULT_ITERATIONS,
  prepared = false
) {
  const camera = harness.output('camera', 'float32', IMAGE_GEOMETRY_CAMERA_WORDS);
  const addStage = (
    stage: Parameters<typeof getImageGeometryCameraKernel>[3],
    destination: GraphDataView<'float32'>,
    bindings: ReturnType<typeof getWGSLKernelBinding>[]
  ) =>
    harness.graph.add(
      createWGSLKernelNode(harness.graph, {
        id: `fit-camera-${stage}`,
        operation: 'GPUImageGeometryEstimate',
        ...getImageGeometryCameraKernel(width, height, maximumIterations, stage),
        workgroupSize: IMAGE_GEOMETRY_WORKGROUP_SIZE,
        guardIndex: stage === 'samples',
        bindings: [...bindings, getWGSLKernelBinding('destination', destination, 'read_write')]
      })
    );
  const pointsBinding = getWGSLKernelBinding('points', points);
  const imageFlags = getWGSLKernelBinding('imageFlags', harness.mask(Uint32Array.of(0)).view);
  if (prepared) {
    const range = harness.output('camera-range', 'float32', 4);
    const samples = harness.output(
      'camera-samples',
      'float32',
      IMAGE_GEOMETRY_CAMERA_SAMPLE_COUNT * IMAGE_GEOMETRY_CAMERA_SAMPLE_WORDS
    );
    const coarse = harness.output(
      'camera-coarse',
      'float32',
      2 * IMAGE_GEOMETRY_CAMERA_COARSE_PROBES
    );
    const rangeBinding = getWGSLKernelBinding('cameraRange', range);
    const preparedBindings = [rangeBinding, getWGSLKernelBinding('cameraSamples', samples)];
    addStage('range', range, [pointsBinding, imageFlags]);
    addStage('samples', samples, [pointsBinding, rangeBinding]);
    addStage('coarse', coarse, preparedBindings);
    addStage('refine', camera, [...preparedBindings, getWGSLKernelBinding('coarseScores', coarse)]);
  } else {
    addStage('direct', camera, [pointsBinding, imageFlags]);
  }
  return camera;
}

async function fitAnalyticCamera(
  device: Device,
  width: number,
  height: number,
  points: Float32Array,
  maximumIterations = IMAGE_GEOMETRY_DEFAULT_ITERATIONS,
  prepared = false
) {
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    addCameraFit(harness, width, height, harness.floats(points).view, maximumIterations, prepared);
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    return await harness.read('camera');
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}

it('uses the reference 64-square nearest samples, preserving even columns of a 128-wide image', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = analyticPoints(
    128,
    64,
    1.4,
    0.75,
    (column, row) => 1 + row / 64 + column / 256,
    column => (column % 2 === 0 ? MASK_JUST_ABOVE : MASK_JUST_BELOW)
  );
  for (let offset = 4; offset < points.length; offset += 8) {
    points[offset] = 40;
    points[offset + 1] = 40;
  }
  const fit = await fitAnalyticCamera(device, 128, 64, points);
  expectClose('alternating camera', fit, synthetic.handChecks.alternatingCamera, 2e-4, 2e-4);
}, 120_000);

it('rejects uninformative depth variation and identifies nearly equal depths by the scaled Jacobian', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const deficient = analyticPoints(3, 1, 1, 0, column => (column === 1 ? 2 : 1));
  const rejected = await fitAnalyticCamera(device, 3, 1, deficient);
  expect(rejected.slice(0, 5)).toEqual([0, 0, 0, 0, 0]);
  const close = analyticPoints(2, 1, 1, -1, column => 1 + 2 ** -18 + column * 2 ** -21);
  const resolved = await fitAnalyticCamera(device, 2, 1, close);
  expectClose('near-depth camera', resolved, synthetic.handChecks.nearDepthCamera, 2e-4, 2e-4);
  expect(resolved[1]).toBe(1 + 2 ** -18);
  expectClose('nearest fitted depth', resolved.slice(6), [2 ** -18], 0, 2e-4);
}, 120_000);

it.each([
  false,
  true
])('finds a positive focal length between infeasible coarse probes with preparation %s', async prepared => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {interiorCamera, interiorPoints, interiorMask} = synthetic.handChecks;
  const points = Float32Array.from(
    interiorMask.flatMap((keep, pixel) => [
      ...interiorPoints.slice(3 * pixel, 3 * pixel + 3),
      keep ? 1 : -1
    ])
  );
  const fit = await fitAnalyticCamera(
    device,
    4,
    1,
    points,
    IMAGE_GEOMETRY_DEFAULT_ITERATIONS,
    prepared
  );
  expectClose('interior camera', fit, interiorCamera, 0, 0.005);
}, 120_000);

it.each([
  false,
  true
])('distinguishes a settled domain endpoint from an exhausted interior refinement with preparation %s', async prepared => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {boundaryCamera, exhaustedCamera, maskedPoints, mask} = synthetic.handChecks;
  const boundary = analyticPoints(
    3,
    2,
    1.4,
    600,
    (column, row) => maskedPoints[(row * 3 + column) * 3 + 2]
  );
  const boundaryFit = await fitAnalyticCamera(
    device,
    3,
    2,
    boundary,
    IMAGE_GEOMETRY_DEFAULT_ITERATIONS,
    prepared
  );
  expectClose('boundary camera', boundaryFit, boundaryCamera, 3e-4, 2e-4);
  expect(boundaryFit.slice(2, 6)).toEqual([1, 0, 1, 23]);

  const interior = analyticPoints(
    3,
    2,
    1.4,
    0.75,
    (column, row) => maskedPoints[(row * 3 + column) * 3 + 2]
  );
  for (const [pixel, valid] of mask.entries()) interior[pixel * 4 + 3] = valid ? 1 : -1;
  const exhaustedFit = await fitAnalyticCamera(device, 3, 2, interior, 3, prepared);
  expectClose('exhausted camera', exhaustedFit, exhaustedCamera, 3e-4, 2e-4);
  expect(exhaustedFit.slice(2, 6)).toEqual([1, 1, 0, 3]);
}, 120_000);

function addGeometryPublication(
  harness: ReturnType<typeof createHarness>,
  width: number,
  height: number,
  points: GraphDataView<'float32'>,
  normals: GraphDataView<'float32'>,
  camera: GraphDataView<'float32'>,
  scaleLogit = 0
) {
  const {graph} = harness;
  const pixels = width * height;
  const availability = harness.output('availability', 'uint32', pixels);
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'project-test-points',
      operation: 'GPUImageGeometryEstimate',
      ...getImageGeometryPointPublicationKernel(width, height, true),
      bindings: [
        getWGSLKernelBinding('points', points),
        getWGSLKernelBinding('normalLogits', normals),
        getWGSLKernelBinding('camera', camera),
        getWGSLKernelBinding('scale', harness.floats(Float32Array.of(scaleLogit)).view),
        getWGSLKernelBinding('imageFlags', harness.mask(Uint32Array.of(0)).view),
        getWGSLKernelBinding(
          'pointMap',
          harness.output('pointMap', 'float32x3', pixels),
          'read_write'
        ),
        getWGSLKernelBinding('depth', harness.output('depth', 'float32', pixels), 'read_write'),
        getWGSLKernelBinding('availability', availability, 'read_write')
      ]
    })
  );
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'project-test-normals',
      operation: 'GPUImageGeometryEstimate',
      ...getImageGeometryNormalPublicationKernel(pixels),
      bindings: [
        getWGSLKernelBinding('source', normals),
        getWGSLKernelBinding('availability', availability),
        getWGSLKernelBinding(
          'normals',
          harness.output('normals', 'float32x3', pixels),
          'read_write'
        ),
        getWGSLKernelBinding(
          'validity',
          harness.output('validity', 'uint32', pixels),
          'read_write'
        ),
        getWGSLKernelBinding('flags', harness.output('flags', 'uint32', 1), 'atomic')
      ]
    })
  );
}

it('publishes precise depth and XYZ next to a nonrepresentable camera shift', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const nearestDepth = 1.1e-6;
    const depthDelta = 2 ** -20;
    const points = harness.floats(
      analyticPoints(2, 1, 1, -1 + nearestDepth, column => 1 + column * depthDelta)
    ).view;
    const normals = harness.floats(Float32Array.of(0, 0, 1, 0, 0, 1)).view;
    const camera = addCameraFit(harness, 2, 1, points);
    addGeometryPublication(harness, 2, 1, points, normals, camera);
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    const nextDepth = nearestDepth + depthDelta;
    const plane = 1 / Math.sqrt(5);
    expect(await harness.read('validity')).toEqual([1, 1]);
    expectClose(
      'near-camera depth',
      await harness.read('depth'),
      [nearestDepth, nextDepth],
      0,
      0.002
    );
    expectClose(
      'near-camera XYZ',
      await harness.read('pointMap'),
      [-plane * nearestDepth, 0, nearestDepth, plane * nextDepth, 0, nextDepth],
      0,
      0.002
    );
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

it.each([
  {scaleLogit: 90, fittedDepth: 0.01},
  {scaleLogit: -110, fittedDepth: 1e38}
])('publishes finite metric geometry with scale logit $scaleLogit', async ({
  scaleLogit,
  fittedDepth
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const points = harness.floats(Float32Array.of(0, 0, 1, 1, 0, 0, 1, 1)).view;
    const normals = harness.floats(Float32Array.of(0, 0, 1, 0, 0, 1)).view;
    const camera = harness.floats(Float32Array.of(1, 1, 1, 0, 0, 24, fittedDepth)).view;
    addGeometryPublication(harness, 2, 1, points, normals, camera, scaleLogit);
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    const expected = fittedDepth * Math.exp(scaleLogit);
    const lateral = expected / Math.sqrt(5);
    expect(await harness.read('validity')).toEqual([1, 1]);
    expect(await harness.read('flags')).toEqual([1]);
    expectClose('metric depth', await harness.read('depth'), [expected, expected], 0, 3e-6);
    expectClose(
      'metric XYZ',
      await harness.read('pointMap'),
      [-lateral, 0, expected, lateral, 0, expected],
      0,
      3e-6
    );
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

it('publishes unit normals only for pixels with usable learned directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const points = harness.floats(
      Float32Array.from([1, 1, 1, -1, 1].flatMap(logit => [0, 0, 1, logit]))
    ).view;
    const normals = harness.floats(
      Float32Array.of(0, 0, 0, 0, 0, 5e-13, 8e-13, 8e-13, 0, 0, 0, 0, 0, 0, 1)
    ).view;
    const camera = harness.floats(Float32Array.of(1, 1, 1, 0, 0, 24, 1)).view;
    addGeometryPublication(harness, 5, 1, points, normals, camera);
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await harness.read('validity')).toEqual([0, 0, 1, 0, 1]);
    expect(await harness.read('availability')).toEqual([2, 2, 1, 0, 1]);
    expect(await harness.read('flags')).toEqual([3]);
    expectClose('usable depth', await harness.read('depth'), [NaN, NaN, 1, NaN, 1], 0, 1e-6);
    expectClose(
      'unit normals',
      await harness.read('normals'),
      [0, 0, 0, 0, 0, 0, Math.SQRT1_2, Math.SQRT1_2, 0, 0, 0, 0, 0, 0, 1],
      0,
      1e-6
    );
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

it('publishes representable extreme lateral coordinates and the float32 sigmoid mask boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const logits = [2 ** -26, MASK_JUST_BELOW, MASK_JUST_ABOVE, 2 ** -23];
    const points = harness.floats(
      Float32Array.from(logits.flatMap(logit => [0, 0, 1e38, logit]))
    ).view;
    const normals = harness.floats(Float32Array.from(logits.flatMap(() => [0, 0, 1]))).view;
    const camera = harness.floats(Float32Array.of(0.25, 1e38, 1, 0, 0, 24, 1e38)).view;
    addGeometryPublication(harness, 2, 2, points, normals, camera);
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    const component = 1e38 / (0.25 * Math.sqrt(8));
    expectClose(
      'range-safe XYZ',
      await harness.read('pointMap'),
      [NaN, NaN, NaN, NaN, NaN, NaN, -component, component, 1e38, component, component, 1e38],
      0,
      2e-6
    );
    expectClose('metric depth', await harness.read('depth'), [NaN, NaN, 1e38, 1e38], 0, 2e-6);
    expect(await harness.read('validity')).toEqual([0, 0, 1, 1]);
    expect(await harness.read('normals')).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1]);
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

it('retains a negative GELU activation through a large projection weight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const source = harness.floats(Float32Array.of(-9, 1e18)).view;
    const projected = harness.output('projected', 'float32', 1);
    harness.graph.add(
      createWGSLKernelNode(harness.graph, {
        id: 'project-gelu-tail',
        operation: 'GPUImageGeometryEstimate',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('source', source),
          getWGSLKernelBinding('projected', projected, 'read_write')
        ],
        declarations: DEPTH_GELU_WGSL,
        body: 'projected[projectedOffset] = gelu(source[sourceOffset]) * source[sourceOffset + 1u];'
      })
    );
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    // The shader's complementary-erf approximation has about 1.5% relative error here.
    expectClose(
      'projected GELU tail',
      await harness.read('projected'),
      [synthetic.handChecks.geluTailProjection],
      0,
      0.025
    );
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

async function runSyntheticOperation(device: Device, valid: boolean, includeNormals: boolean) {
  const {width, height, tokenBudget} = synthetic;
  const [red, green, blue] = createImage(width, height);
  const inputValidity = new Uint32Array(red.length).fill(1);
  if (!valid) inputValidity[0] = 0;
  const inputs: Record<string, OperationGraphInput> = {
    red: {format: 'float32', values: red},
    green: {format: 'float32', values: green},
    blue: {format: 'float32', values: blue},
    mask: {format: 'uint32', values: inputValidity}
  };
  const shards = synthetic.shards.map((encoded, index) => {
    const name = `shard-${index}`;
    inputs[name] = {format: 'float32', values: decodeFloats(encoded)};
    return name;
  });
  const outputs = Object.keys(synthetic.outputs).filter(
    name => includeNormals || name !== 'normals'
  );
  return runOperationGraph(device, {
    inputs,
    outputs,
    operations: [
      new GPUImageGeometryEstimateOperation({
        device,
        grid: {width, height},
        tokenBudget,
        model: SYNTHETIC_GEOMETRY_MODEL,
        executionMode: 'optimized',
        image: [{values: 'red', validity: 'mask'}, {values: 'green'}, {values: 'blue'}],
        weights: {
          layout: getImageGeometryWeightLayout(SYNTHETIC_GEOMETRY_MODEL, SYNTHETIC_SHARD_BYTES),
          buffers: shards
        },
        output: {
          pointMap: 'pointMap',
          depth: 'depth',
          ...(includeNormals ? {normals: 'normals'} : {}),
          fieldOfView: 'fieldOfView',
          validity: 'validity',
          cameraBoundary: 'cameraBoundary',
          status: {
            complete: 'complete',
            approximation: 'approximation',
            converged: 'converged',
            iterationLimitReached: 'iterationLimitReached',
            iterationCount: 'iterationCount'
          }
        }
      })
    ]
  });
}

it.each([
  {valid: true},
  {valid: false}
])('runs the public operation graph with valid input $valid', async ({valid}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runSyntheticOperation(device, valid, true);
  for (const [name, expected] of Object.entries(synthetic.outputs)) {
    const actual = result[name];
    if (valid && typeof expected === 'string') {
      expectClose(
        name,
        actual,
        decodeFloats(expected),
        name === 'fieldOfView' ? 0.025 : 0.002,
        3e-4
      );
    } else if (valid) {
      expect(Array.from(actual), name).toEqual(expected);
    } else {
      const invalid = ['pointMap', 'depth', 'fieldOfView'].includes(name) ? NaN : 0;
      const length = typeof expected === 'string' ? decodeFloats(expected).length : expected.length;
      expect(Array.from(actual), name).toEqual(new Array(length).fill(invalid));
    }
  }
}, 120_000);

it('publishes identical synthetic geometry and camera status with and without normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const withNormals = await runSyntheticOperation(device, true, true);
  const withoutNormals = await runSyntheticOperation(device, true, false);
  expect(Array.from(withNormals['validity'])).toEqual(synthetic.outputs.validity);
  expect(withoutNormals).not.toHaveProperty('normals');
  for (const name of Object.keys(synthetic.outputs).filter(name => name !== 'normals')) {
    expect(withoutNormals[name], name).toEqual(withNormals[name]);
  }
}, 120_000);

const weightDirectory = import.meta.env['VITE_MOGE_WEIGHTS'];

it('adds the final mask bias after opposite projected branches cancel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const {width, height, tokenBudget} = synthetic;
    const model = SYNTHETIC_GEOMETRY_MODEL;
    const layout = getImageGeometryWeightLayout(model, SYNTHETIC_SHARD_BYTES);
    const shards = synthetic.shards.map(decodeFloats);
    const finalBias = 2 ** -23;
    const replaceTensor = (name: string, replacement: number[]) => {
      const {buffer, offset, shape} = layout.tensors[name];
      const length = getImageGeometryElementCount(shape);
      shards[buffer].fill(0, offset, offset + length);
      shards[buffer].set(replacement, offset);
    };
    replaceTensor('mask_head.input_blocks.4.weight', []);
    replaceTensor('mask_head.input_blocks.4.bias', [2]);
    replaceTensor('mask_head.resamplers.3.1.weight', []);
    replaceTensor('mask_head.resamplers.3.1.bias', [-2]);
    replaceTensor('mask_head.output_blocks.4.weight', [1]);
    replaceTensor('mask_head.output_blocks.4.bias', [finalBias]);
    const buffers = shards.map(shard => harness.floats(shard).view);
    const [red, green, blue] = createImage(width, height).map(channel =>
      band(harness.floats(channel).view)
    );
    const modes = [
      {id: 'reference', executionMode: 'reference'},
      {id: 'polyphase', executionMode: 'optimized'}
    ] as const;
    for (const {id, executionMode} of modes) {
      const plan = resolveImageGeometryProps({
        id,
        device,
        grid: {width, height},
        tokenBudget,
        model,
        executionMode,
        image: [red, green, blue],
        weights: {layout, buffers},
        output: outputViews(harness, width * height, false, `${id}-`)
      });
      harness.graph.add({
        getCommandNodes: graph =>
          createImageGeometryNodes(graph, plan, (name, source) => {
            if (name !== 'mask_head-logits') return [];
            return [
              createWGSLKernelNode(graph, {
                id: `${id}-capture-mask`,
                operation: 'ObserveImageGeometryStage',
                invocationCount: source.length,
                bindings: [
                  getWGSLKernelBinding('source', source),
                  getWGSLKernelBinding(
                    'destination',
                    harness.output(`${id}-mask`, 'float32', source.length),
                    'read_write'
                  )
                ],
                body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
              })
            ];
          })
      });
    }
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    for (const {id} of modes) {
      const logits = await harness.read(`${id}-mask`);
      expect(logits.length).toBeGreaterThan(0);
      expect(
        logits.every(logit => logit === finalBias),
        id
      ).toBe(true);
    }
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

it('keeps extreme finite decoder inputs representable in the direct float32 kernel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const shape = {width: 4, height: 4, channels: 1};
    const value = 2 ** 123;
    const source = harness.floats(new Float32Array(16).fill(value)).view;
    const weights = harness.floats(Float32Array.of(0, 0, 0, 0, 1, 0, 0, 0, 0)).view;
    const bias = harness.floats(Float32Array.of(0)).view;
    const {graph} = harness;
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'direct-identity',
        operation: 'GPUImageGeometryEstimate',
        ...getImageGeometryConvolutionKernel(shape, shape, 3, false, false),
        guardIndex: false,
        workgroupSize: IMAGE_GEOMETRY_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('source', source),
          getWGSLKernelBinding('weights', weights),
          getWGSLKernelBinding('bias', bias),
          getWGSLKernelBinding('destination', harness.output('direct', 'float32', 16), 'read_write')
        ]
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await harness.read('direct')).toEqual(new Array(16).fill(value));
    // Both Winograd axes amplify this input. WGSL does not prescribe a GPU overflow result.
    const largestFloat32 = (2 - 2 ** -23) * 2 ** 127;
    expect(36 * value).toBeGreaterThan(largestFloat32);
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}, 120_000);

async function runTiledAttention(
  device: Device,
  tokens: number,
  heads: number,
  queriesPerGroup: number,
  projections: Float32Array
) {
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const width = heads * 64;
    const kernel = getImageGeometryTiledAttention(tokens, width, heads, 16 * 1024);
    if (!kernel) throw new Error('Expected an eligible tiled attention kernel');
    expect(kernel.invocationCount).toBe(
      Math.ceil(tokens / queriesPerGroup) * heads * kernel.workgroupSize
    );
    harness.graph.add(
      createWGSLKernelNode(harness.graph, {
        id: 'tiled-attention',
        operation: 'GPUImageGeometryEstimate',
        ...kernel,
        guardIndex: false,
        bindings: [
          getWGSLKernelBinding('projections', harness.floats(projections).view),
          getWGSLKernelBinding(
            'destination',
            harness.output('output', 'float32', tokens * width),
            'read_write'
          )
        ]
      })
    );
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    return await harness.read('output');
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}

it('normalizes tiled attention before accumulating very large V channels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tokens = 32;
  const headWidth = 64;
  const value = 2 ** 123;
  const projections = new Float32Array(tokens * 3 * headWidth);
  for (let token = 0; token < tokens; token++) {
    const offset = (token * 3 + 2) * headWidth;
    projections.fill(value, offset, offset + headWidth);
  }
  const output = await runTiledAttention(device, tokens, 1, 8, projections);
  expect(output.every(actual => actual === value)).toBe(true);
}, 120_000);

it('matches a softmax oracle for tiled attention with four queries per group and padded keys', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tokens = 401;
  const heads = 2;
  const headWidth = 64;
  const width = headWidth * heads;
  const projections = new Float32Array(tokens * 3 * width);
  for (let token = 0; token < tokens; token++) {
    const base = token * 3 * width;
    for (let head = 0; head < heads; head++) {
      const headStart = base + head * headWidth;
      projections[headStart] = (token % 5) - head;
      projections[headStart + width] = ((token * (head + 1)) % 23) / 4;
      for (let channel = 0; channel < headWidth; channel++) {
        projections[headStart + 2 * width + channel] = (token % 11) / 8 + head + channel / 64;
      }
    }
  }
  const output = await runTiledAttention(device, tokens, heads, 4, projections);
  for (const query of [0, 3, 4, 63, 199, tokens - 1]) {
    for (let head = 0; head < heads; head++) {
      const headStart = head * headWidth;
      const queryValue = projections[query * 3 * width + headStart];
      const probabilities = Array.from({length: tokens}, (_, key) =>
        Math.exp((queryValue / 8) * projections[(key * 3 + 1) * width + headStart])
      );
      const total = probabilities.reduce((sum, value) => sum + value, 0);
      const expected = Array.from({length: headWidth}, (_, channel) =>
        probabilities.reduce(
          (sum, weight, key) =>
            sum + (weight / total) * projections[(key * 3 + 2) * width + headStart + channel],
          0
        )
      );
      const start = query * width + headStart;
      expectClose(
        `attention query ${query} head ${head}`,
        output.slice(start, start + headWidth),
        expected,
        2e-6,
        2e-6
      );
    }
  }
}, 120_000);

it.runIf(Boolean(weightDirectory))(
  'matches the offline NumPy fixture for the original pinned checkpoint',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {layout, loadShard} = await loadCheckpoint(String(weightDirectory));
    await runModel(device, checkpoint, layout, loadShard, undefined, {
      stages: 0.006,
      camera: 0.005,
      output: 0.008,
      fov: 0.15
    });
  },
  240_000
);

async function checkCheckpointParity(
  tokenBudget: number,
  grid: {width: number; height: number},
  rgb: readonly Float32Array[],
  expectMixedValidity = false
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    const {layout, loadShard} = await loadCheckpoint(String(weightDirectory));
    const buffers = [];
    for (const [index, length] of layout.bufferLengths.entries()) {
      const shard = await loadShard(index);
      expect(shard.length).toBe(length);
      buffers.push(harness.floats(shard).view);
    }
    const {width, height} = grid;
    const [red, green, blue] = rgb.map(channel => band(harness.floats(channel).view));
    for (const executionMode of ['reference', 'optimized'] as const) {
      harness.graph.add(
        new GPUImageGeometryEstimate({
          id: executionMode,
          device,
          grid: {width, height},
          tokenBudget,
          executionMode,
          image: [red, green, blue],
          weights: {layout, buffers},
          output: outputViews(harness, width * height, false, `${executionMode}-`)
        })
      );
    }
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);
    const referenceValidity = await harness.read('reference-validity');
    expect(referenceValidity).toContain(1);
    if (expectMixedValidity) expect(referenceValidity).toContain(0);
    for (const name of [
      'validity',
      'complete',
      'approximation',
      'converged',
      'cameraBoundary',
      'iterationLimitReached'
    ]) {
      expect(await harness.read(`optimized-${name}`), name).toEqual(
        await harness.read(`reference-${name}`)
      );
    }
    expectClose(
      'depth',
      await harness.read('optimized-depth'),
      await harness.read('reference-depth'),
      0,
      0.005
    );
    expectClose(
      'pointMap',
      await harness.read('optimized-pointMap'),
      await harness.read('reference-pointMap'),
      1e-6,
      0.005
    );
    expectClose(
      'fieldOfView',
      await harness.read('optimized-fieldOfView'),
      await harness.read('reference-fieldOfView'),
      0,
      0.005
    );
  } finally {
    compiled?.destroy();
    harness.destroy();
  }
}

it.runIf(Boolean(weightDirectory)).each([300, 400])(
  'keeps optimized checkpoint depth within 0.5% at 256x192 and %i tokens without normals',
  async tokenBudget => {
    await checkCheckpointParity(tokenBudget, {width: 256, height: 192}, createImage(256, 192));
  },
  240_000
);

it.runIf(Boolean(weightDirectory))(
  'preserves checkpoint validity and depth on a held-out camera frame',
  async context => {
    const url = `${imageGeometryFixtureURL(String(weightDirectory))}/held-out-camera.jpg`;
    const response = await fetch(url);
    if (response.status === 404 || response.headers.get('content-type')?.includes('text/html')) {
      context.skip('Optional held-out-camera.jpg is missing from the local checkpoint directory');
    }
    expect(response.ok, url).toBe(true);
    const width = 192;
    const height = 256;
    const decodeWidth = width * 2;
    const decodeHeight = height * 2;
    const bitmap = await createImageBitmap(await response.blob(), {
      resizeWidth: decodeWidth,
      resizeHeight: decodeHeight,
      resizeQuality: 'high',
      premultiplyAlpha: 'none',
      colorSpaceConversion: 'none'
    });
    let pixels: Uint8ClampedArray;
    try {
      const canvas = new OffscreenCanvas(decodeWidth, decodeHeight).getContext('2d');
      if (!canvas) throw new Error('Camera fixture requires an offscreen 2D context');
      canvas.drawImage(bitmap, 0, 0);
      pixels = canvas.getImageData(0, 0, decodeWidth, decodeHeight).data;
    } finally {
      bitmap.close();
    }
    // The demo uses the already-rectified JPEG, a uniform working scale, and a centered crop.
    // With zero distortion the ray unprojection and reprojection cancel the intrinsics.
    const workingSensorWidth = (1550 * height) / 2048;
    const cropX = (workingSensorWidth - width) / 2;
    const workingRGB = new Uint8ClampedArray(width * height * 3);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const sampleX = ((column + 0.5 + cropX) * decodeWidth) / workingSensorWidth - 0.5;
        const sampleY = ((row + 0.5) * decodeHeight) / height - 0.5;
        const x = Math.floor(sampleX);
        const y = Math.floor(sampleY);
        const xWeight = sampleX - x;
        const yWeight = sampleY - y;
        const upper = 4 * (y * decodeWidth + x);
        const lower = upper + 4 * decodeWidth;
        for (let channel = 0; channel < 3; channel++) {
          const top =
            (1 - xWeight) * pixels[upper + channel] + xWeight * pixels[upper + 4 + channel];
          const bottom =
            (1 - xWeight) * pixels[lower + channel] + xWeight * pixels[lower + 4 + channel];
          workingRGB[(row * width + column) * 3 + channel] = (1 - yWeight) * top + yWeight * bottom;
        }
      }
    }
    const bands = [0, 1, 2].map(channel =>
      Float32Array.from(
        {length: width * height},
        (_, pixel) => workingRGB[pixel * 3 + channel] / 255
      )
    );
    await checkCheckpointParity(300, {width, height}, bands, true);
  },
  240_000
);
