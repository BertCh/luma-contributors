// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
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
import {
  getImageGeometryCameraKernel,
  IMAGE_GEOMETRY_CAMERA_WORDS,
  IMAGE_GEOMETRY_DEFAULT_ITERATIONS
} from '../../../src/raster-analysis/image-geometry/image-geometry-camera';
import {
  getImageGeometryNormalPublicationKernel,
  getImageGeometryPointPublicationKernel,
  IMAGE_GEOMETRY_WORKGROUP_SIZE
} from '../../../src/raster-analysis/image-geometry/image-geometry-kernels';
import {createImageGeometryNodes} from '../../../src/raster-analysis/image-geometry/image-geometry-nodes';
import {DEPTH_GELU_WGSL} from '../../../src/raster-analysis/monocular-depth/monocular-depth-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import checkpoint from './checkpoint-expected.json';
import synthetic from './synthetic-expected.json';
import {
  band,
  createImage,
  decodeFloats,
  readFloats,
  SYNTHETIC_GEOMETRY_MODEL,
  SYNTHETIC_SHARD_BYTES
} from './image-geometry-test-data';

type Format = 'float32' | 'float32x2' | 'float32x3' | 'uint32';
type Fixture = Pick<typeof synthetic, 'width' | 'height' | 'tokenBudget' | 'outputs'> & {
  stages: Record<string, string>;
};

function createHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; format: Format}>();
  let serial = 0;
  const attach = <FormatName extends Format>(
    buffer: Buffer,
    format: FormatName,
    length: number
  ) => {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `geometry-test-${serial++}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length});
  };
  return {
    graph,
    floats(values: Float32Array) {
      const buffer = createInputBuffer(device, values);
      return {buffer, view: attach(buffer, 'float32', values.length)};
    },
    mask(values: Uint32Array) {
      const buffer = createInputBuffer(device, values);
      return {buffer, view: attach(buffer, 'uint32', values.length)};
    },
    output<FormatName extends Format>(name: string, format: FormatName, length: number) {
      const components = format === 'float32x3' ? 3 : format === 'float32x2' ? 2 : 1;
      const buffer = createOutputBuffer(device, length * components);
      outputs.set(name, {buffer, format});
      return attach(buffer, format, length);
    },
    async read(name: string) {
      const entry = outputs.get(name);
      if (!entry) throw new Error(`Missing test output ${name}`);
      return entry.format === 'uint32' ? readUint32(entry.buffer) : readFloat32(entry.buffer);
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
      buffers.length = 0;
      outputs.clear();
    }
  };
}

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
    `${name}[${largestIndex}]: GPU ${actual[largestIndex]}, NumPy ${expected[largestIndex]}`
  ).toBeLessThanOrEqual(1);
}

function outputViews(harness: ReturnType<typeof createHarness>, pixels: number) {
  return {
    pointMap: harness.output('pointMap', 'float32x3', pixels),
    depth: harness.output('depth', 'float32', pixels),
    normals: harness.output('normals', 'float32x3', pixels),
    validity: harness.output('validity', 'uint32', pixels),
    fieldOfView: harness.output('fieldOfView', 'float32x2', 1),
    cameraBoundary: harness.output('cameraBoundary', 'uint32', 1),
    status: {
      complete: harness.output('complete', 'uint32', 1),
      approximation: harness.output('approximation', 'uint32', 1),
      converged: harness.output('converged', 'uint32', 1),
      iterationLimitReached: harness.output('iterationLimitReached', 'uint32', 1),
      iterationCount: harness.output('iterationCount', 'uint32', 1)
    }
  };
}

async function runModel(
  device: Device,
  fixture: Fixture,
  layout: ImageGeometryWeightLayout,
  loadShard: (index: number) => Promise<Float32Array>,
  model?: GPUImageGeometryEstimateProps['model'],
  compare = {stages: 8e-5, camera: 0.002, output: 0.002, fov: 0.025},
  replayMask = false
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

it('matches independent float64 NumPy through RGB resize, encoder, all decoder heads and metric geometry, including masked replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await runModel(
    device,
    synthetic,
    getImageGeometryWeightLayout(SYNTHETIC_GEOMETRY_MODEL, SYNTHETIC_SHARD_BYTES),
    async index => decodeFloats(synthetic.shards[index]),
    SYNTHETIC_GEOMETRY_MODEL,
    undefined,
    true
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
  maximumIterations = IMAGE_GEOMETRY_DEFAULT_ITERATIONS
) {
  const camera = harness.output('camera', 'float32', IMAGE_GEOMETRY_CAMERA_WORDS);
  harness.graph.add(
    createWGSLKernelNode(harness.graph, {
      id: 'fit-camera',
      operation: 'GPUImageGeometryEstimate',
      ...getImageGeometryCameraKernel(width, height, maximumIterations),
      workgroupSize: IMAGE_GEOMETRY_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        getWGSLKernelBinding('points', points),
        getWGSLKernelBinding('imageFlags', harness.mask(Uint32Array.of(0)).view),
        getWGSLKernelBinding('destination', camera, 'read_write')
      ]
    })
  );
  return camera;
}

async function fitAnalyticCamera(
  device: Device,
  width: number,
  height: number,
  points: Float32Array,
  maximumIterations = IMAGE_GEOMETRY_DEFAULT_ITERATIONS
) {
  const harness = createHarness(device);
  let compiled: ReturnType<typeof harness.graph.compile> | undefined;
  try {
    addCameraFit(harness, width, height, harness.floats(points).view, maximumIterations);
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

it('finds a positive focal length between infeasible coarse probes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {interiorCamera, interiorPoints, interiorMask} = synthetic.handChecks;
  const points = Float32Array.from(
    interiorMask.flatMap((keep, pixel) => [
      ...interiorPoints.slice(3 * pixel, 3 * pixel + 3),
      keep ? 1 : -1
    ])
  );
  const fit = await fitAnalyticCamera(device, 4, 1, points);
  expectClose('interior camera', fit, interiorCamera, 0, 0.005);
}, 120_000);

it('distinguishes a settled domain endpoint from an exhausted interior refinement', async () => {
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
  const boundaryFit = await fitAnalyticCamera(device, 3, 2, boundary);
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
  const exhaustedFit = await fitAnalyticCamera(device, 3, 2, interior, 3);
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
      ...getImageGeometryPointPublicationKernel(width, height),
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

it.each([
  {valid: true},
  {valid: false}
])('runs the public operation graph with valid input $valid', async ({valid}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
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
  const outputs = Object.keys(synthetic.outputs);
  const result = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [
      new GPUImageGeometryEstimateOperation({
        device,
        grid: {width, height},
        tokenBudget,
        model: SYNTHETIC_GEOMETRY_MODEL,
        image: [{values: 'red', validity: 'mask'}, {values: 'green'}, {values: 'blue'}],
        weights: {
          layout: getImageGeometryWeightLayout(SYNTHETIC_GEOMETRY_MODEL, SYNTHETIC_SHARD_BYTES),
          buffers: shards
        },
        output: {
          pointMap: 'pointMap',
          depth: 'depth',
          normals: 'normals',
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

const weightDirectory = import.meta.env['VITE_MOGE_WEIGHTS'];
it.runIf(Boolean(weightDirectory))(
  'matches the offline NumPy fixture for the original pinned checkpoint',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const directory = String(weightDirectory).replace(/\/$/, '');
    const encoded = directory.split('/').map(encodeURIComponent).join('/');
    const root = directory.startsWith('/') ? `/@fs${encoded}` : `/${encoded}`;
    const response = await fetch(`${root}/moge-2-vits-normal-layout.json`);
    expect(response.ok).toBe(true);
    const layout = (await response.json()) as ImageGeometryWeightLayout & {shardFiles: string[]};
    expect(layout.shardFiles).toHaveLength(checkpoint.sha256.length);
    expect(layout.bufferLengths).toEqual(checkpoint.bufferLengths);
    await runModel(
      device,
      checkpoint,
      layout,
      async index => {
        const relativePath = layout.shardFiles[index].split('/').map(encodeURIComponent).join('/');
        const url = `${root}/${relativePath}`;
        const shard = await fetch(url);
        expect(shard.ok, url).toBe(true);
        const bytes = await shard.arrayBuffer();
        const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
        expect(Array.from(digest, value => value.toString(16).padStart(2, '0')).join('')).toBe(
          checkpoint.sha256[index]
        );
        return readFloats(bytes);
      },
      undefined,
      {stages: 0.006, camera: 0.005, output: 0.008, fov: 0.15}
    );
  },
  240_000
);
