// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core';
import {
  GPURasterMonocularDepth,
  GPURasterMonocularDepthOperation,
  getMonocularDepthWeightLayout,
  type GPURasterMonocularDepthProps
} from '../../../src/raster-analysis/monocular-depth';
import {resolveMonocularDepthProps} from '../../../src/raster-analysis/monocular-depth/gpu-raster-monocular-depth';
import {
  getDepthAttentionKernel,
  getDepthLayerNormBody
} from '../../../src/raster-analysis/monocular-depth/monocular-depth-kernels';
import {createMonocularDepthNodes} from '../../../src/raster-analysis/monocular-depth/monocular-depth-nodes';
import {DEPTH_KERNEL_WORKGROUP_SIZE} from '../../../src/raster-analysis/monocular-depth/monocular-depth-plan';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import checkpoint from './fixtures/checkpoint-expected.json';
import nativeGrid from './fixtures/native-grid-expected.json';
import synthetic from './fixtures/synthetic-expected.json';
import {
  band,
  decodeDepthFloats,
  depthImage,
  depthWeights,
  readDepthFloats,
  SYNTHETIC_DEPTH_MODEL
} from './monocular-depth-test-data';

type DepthHarness = ReturnType<typeof createRasterTimeSeriesHarness>;

function importDepthBuffer<Format extends 'float32' | 'uint32'>(
  graph: DepthHarness['graph'],
  id: string,
  buffer: Buffer,
  format: Format
) {
  const handle = graph.importBuffer(
    {id, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return graph.createDataView(handle, {
    format,
    length: buffer.byteLength / Float32Array.BYTES_PER_ELEMENT
  });
}

function expectDepthClose(
  stage: string,
  values: ArrayLike<number>,
  expected: ArrayLike<number>,
  absoluteTolerance: number,
  relativeTolerance: number
) {
  expect(values.length, stage).toBe(expected.length);
  let worstRatio = 0;
  let worstIndex = 0;
  for (let index = 0; index < expected.length; index++) {
    const difference = Math.abs(values[index] - expected[index]);
    const limit = absoluteTolerance + relativeTolerance * Math.abs(expected[index]);
    const ratio = Number.isFinite(difference) ? difference / limit : Infinity;
    if (ratio > worstRatio) {
      worstRatio = ratio;
      worstIndex = index;
    }
  }
  expect(
    worstRatio,
    `${stage} at ${worstIndex}: GPU ${values[worstIndex]}, NumPy ${expected[worstIndex]}`
  ).toBeLessThanOrEqual(1);
}

function outputFor(harness: DepthHarness, pixels: number) {
  return {
    depth: harness.output('depth', 'float32', pixels),
    validity: harness.output('validity', 'uint32', pixels),
    status: {complete: harness.output('complete', 'uint32', 1)}
  };
}

it.each([
  {name: 'resized RGB and position grid across the full model', fixture: synthetic, native: false},
  {
    name: 'native-grid tokens, attention across 65 keys, and final depth',
    fixture: nativeGrid,
    native: true
  }
])('matches float64 NumPy for $name', async ({fixture, native}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const {width, height, stages} = fixture;
  const model = native
    ? {...SYNTHETIC_DEPTH_MODEL, positionGridSize: nativeGrid.positionGridSize}
    : SYNTHETIC_DEPTH_MODEL;
  const [red, green, blue] = depthImage(width, height, native);
  const maximumBufferBytes = 180_000;
  const layout = getMonocularDepthWeightLayout(model, maximumBufferBytes);
  const props: GPURasterMonocularDepthProps = {
    device,
    grid: {width, height},
    model,
    image: [band(harness.floats(red)), band(harness.floats(green)), band(harness.floats(blue))],
    weights: {
      buffers: depthWeights(layout).map(weights => harness.floats(weights)),
      maximumBufferBytes
    },
    output: outputFor(harness, width * height)
  };
  const plan = resolveMonocularDepthProps(props);
  const observed: string[] = [];
  const result = await harness.run({
    getCommandNodes(graph) {
      return createMonocularDepthNodes(graph, plan, (stage, view) => {
        if (!Object.hasOwn(stages, stage)) return [];
        observed.push(stage);
        const capture = harness.output(stage, 'float32', view.length);
        return [
          createWGSLKernelNode(graph, {
            id: `observe-${stage}`,
            operation: 'ObserveMonocularDepthStage',
            invocationCount: view.length,
            bindings: [
              {name: 'source', view, type: 'f32', access: 'read'},
              {name: 'destination', view: capture, type: 'f32', access: 'read_write'}
            ],
            body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
          })
        ];
      });
    }
  });
  expect(observed.sort()).toEqual(Object.keys(stages).sort());
  for (const [stage, encoded] of Object.entries(stages)) {
    expectDepthClose(stage, result[stage], decodeDepthFloats(encoded), 8e-5, 2e-4);
  }
  expectDepthClose('depth', result['depth'], decodeDepthFloats(fixture.depth), 8e-5, 2e-4);
  expect(result['validity']).toEqual(new Array(width * height).fill(1));
  expect(result['complete']).toEqual([1]);
}, 120_000);

it('keeps large finite attention logits and LayerNorm rows representable', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const tokens = 65;
  const width = 64;
  const projections = new Float32Array(tokens * width * 3);
  for (let token = 0; token < tokens; token++) {
    const start = token * width * 3;
    projections.fill(2 ** 62, start, start + 2 * width);
    const value = token === tokens - 1 ? 132 : token % 2 === 0 ? 1 : 3;
    for (let channel = 0; channel < width; channel++) {
      projections[start + 2 * width + channel] = value + channel / 8;
    }
  }
  const rows = 4;
  const features = Float32Array.from({length: rows * width}, (_, index) => {
    const sign = index % 2 === 0 ? 1 : -1;
    if (index < width) return sign * 2 ** 62;
    if (index < 2 * width) return sign * 1e-3;
    if (index < 3 * width) return sign * 1.5 * 2 ** 127;
    return 2 ** 100;
  });
  const source = harness.floats(features);
  const projectionView = harness.floats(projections);
  const gain = harness.floats(new Float32Array(width).fill(1));
  const shift = harness.floats(new Float32Array(width));
  const normalized = harness.output('normalized', 'float32', rows * width);
  const attended = harness.output('attended', 'float32', tokens * width);
  const result = await harness.run({
    getCommandNodes: graph => [
      createWGSLKernelNode(graph, {
        id: 'normalize-large-values',
        operation: 'TestDepthLayerNorm',
        invocationCount: rows,
        bindings: [
          {name: 'source', view: source, type: 'f32', access: 'read'},
          {name: 'gain', view: gain, type: 'f32', access: 'read'},
          {name: 'shift', view: shift, type: 'f32', access: 'read'},
          {name: 'destination', view: normalized, type: 'f32', access: 'read_write'}
        ],
        body: getDepthLayerNormBody(width, 0)
      }),
      createWGSLKernelNode(graph, {
        id: 'attend-large-logits',
        operation: 'TestDepthAttention',
        invocationCount: tokens * DEPTH_KERNEL_WORKGROUP_SIZE,
        workgroupSize: DEPTH_KERNEL_WORKGROUP_SIZE,
        guardIndex: false,
        bindings: [
          {name: 'projections', view: projectionView, type: 'f32', access: 'read'},
          {name: 'destination', view: attended, type: 'f32', access: 'read_write'}
        ],
        ...getDepthAttentionKernel(tokens, width, 1)
      })
    ]
  });
  const expectedFeatures = Float64Array.from(features, (value, index) => {
    if (index < width) return Math.sign(value);
    if (index < 2 * width) return value / Math.sqrt(value ** 2 + 1e-6);
    if (index < 3 * width) return Math.sign(value);
    return 0;
  });
  expectDepthClose('normalized rows', result['normalized'], expectedFeatures, 2e-6, 0);
  // Equal logits make the mean across all 65 keys exact in real arithmetic.
  const expectedAttention = Float64Array.from(
    {length: tokens * width},
    (_, index) => 4 + (index % width) / 8
  );
  expectDepthClose(
    'attention with equal large logits',
    result['attended'],
    expectedAttention,
    1e-5,
    0
  );
}, 120_000);

it('runs the published operation form and invalidates the entire image from one masked channel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height} = synthetic;
  const [red, green, blue] = depthImage(width, height);
  const maximumBufferBytes = 180_000;
  const layout = getMonocularDepthWeightLayout(SYNTHETIC_DEPTH_MODEL, maximumBufferBytes);
  const buffers = depthWeights(layout);
  const mask = new Uint32Array(red.length).fill(1);
  mask[mask.length - 1] = 0;
  const inputs: Record<string, OperationGraphInput> = {
    red: {format: 'float32', values: red},
    green: {format: 'float32', values: green},
    blue: {format: 'float32', values: blue},
    mask: {format: 'uint32', values: mask}
  };
  const shards = buffers.map((values, index) => {
    const name = `shard${index}`;
    inputs[name] = {format: 'float32', values};
    return name;
  });
  const result = await runOperationGraph(device, {
    inputs,
    operations: [
      new GPURasterMonocularDepthOperation({
        device,
        grid: {width, height},
        model: SYNTHETIC_DEPTH_MODEL,
        image: [{values: 'red'}, {values: 'green', validity: 'mask'}, {values: 'blue'}],
        weights: {buffers: shards, maximumBufferBytes},
        output: {depth: 'depth', validity: 'validity', status: {complete: 'complete'}}
      })
    ],
    outputs: ['depth', 'validity', 'complete']
  });
  expect(result['complete']).toEqual(new Uint32Array([0]));
  expect(result['validity']).toEqual(new Uint32Array(red.length));
  expect(Array.from(result['depth'])).toEqual(new Array(red.length).fill(NaN));
}, 120_000);

it('replays independent RGB and final-depth failures and clears status after each repair', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height} = synthetic;
  const [red, green, blue] = depthImage(width, height);
  const harness = createRasterTimeSeriesHarness(device);
  const {graph} = harness;
  const input = createInputBuffer(device, red);
  const depthBuffer = createOutputBuffer(device, red.length);
  const validityBuffer = createOutputBuffer(device, red.length);
  const statusBuffer = createOutputBuffer(device, 1);
  const layout = getMonocularDepthWeightLayout(SYNTHETIC_DEPTH_MODEL);
  const packed = depthWeights(layout);
  const weightBuffers = packed.map(shard => createInputBuffer(device, shard));
  const {buffer: biasBuffer, offset: biasOffset} =
    layout.tensors['depth_head.scratch.output_conv2.2.bias'];
  const biasByteOffset = biasOffset * Float32Array.BYTES_PER_ELEMENT;
  const expectedDepth = decodeDepthFloats(synthetic.depth);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPURasterMonocularDepth({
        device,
        grid: {width, height},
        model: SYNTHETIC_DEPTH_MODEL,
        image: [
          band(importDepthBuffer(graph, 'replay-red', input, 'float32')),
          band(harness.floats(green)),
          band(harness.floats(blue))
        ],
        weights: {
          buffers: weightBuffers.map((buffer, index) =>
            importDepthBuffer(graph, `replay-shard-${index}`, buffer, 'float32')
          )
        },
        output: {
          depth: importDepthBuffer(graph, 'replay-depth', depthBuffer, 'float32'),
          validity: importDepthBuffer(graph, 'replay-validity', validityBuffer, 'uint32'),
          status: {complete: importDepthBuffer(graph, 'replay-status', statusBuffer, 'uint32')}
        }
      })
    );
    const executable = graph.compile();
    compiled = executable;
    const verify = async (stage: string, valid: boolean) => {
      submitGraph(device, executable, undefined);
      expect(await readUint32(statusBuffer, 1), stage).toEqual([Number(valid)]);
      expect(await readUint32(validityBuffer, red.length), stage).toEqual(
        new Array(red.length).fill(Number(valid))
      );
      const depth = await readFloat32(depthBuffer, red.length);
      expect(depth, stage).toHaveLength(red.length);
      if (valid) {
        expectDepthClose(stage, depth, expectedDepth, 8e-5, 2e-4);
      } else {
        expect(depth.every(Number.isNaN), stage).toBe(true);
      }
    };

    await verify('baseline', true);
    input.write(Float32Array.of(NaN));
    await verify('NaN RGB alone', false);
    input.write(red);
    await verify('repaired NaN RGB', true);
    input.write(Float32Array.of(1.25));
    await verify('out-of-range finite RGB alone', false);
    input.write(red);
    await verify('repaired range', true);
    weightBuffers[biasBuffer].write(Float32Array.of(NaN), biasByteOffset);
    await verify('NaN output bias with valid RGB', false);
    weightBuffers[biasBuffer].write(
      Float32Array.of(packed[biasBuffer][biasOffset]),
      biasByteOffset
    );
    await verify('repaired output bias', true);
  } finally {
    compiled?.destroy();
    harness.destroy();
    for (const buffer of [input, depthBuffer, validityBuffer, statusBuffer, ...weightBuffers]) {
      buffer.destroy();
    }
  }
}, 120_000);

const checkpointDirectory: string | undefined = import.meta.env[
  'VITE_DEPTH_ANYTHING_SMALL_WEIGHTS'
];

it.runIf(Boolean(checkpointDirectory))(
  'matches the original ZIP checkpoint oracle and detects a square projection transposed only in the upload',
  async () => {
    const directory = checkpointDirectory as string;
    const encoded = directory.replace(/\/$/, '').split('/').map(encodeURIComponent).join('/');
    const root = directory.startsWith('/') ? `/@fs${encoded}` : `/${encoded}`;
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRasterTimeSeriesHarness(device);
    const {graph} = harness;
    const {width, height} = checkpoint;
    const [red, green, blue] = depthImage(width, height);
    const layout = getMonocularDepthWeightLayout();
    const projection = layout.tensors[checkpoint.projectionMutation];
    const [rows, columns] = projection.shape;
    expect(rows).toBe(columns);
    const buffers: Buffer[] = [];
    const depthBuffer = createOutputBuffer(device, width * height);
    const statusBuffer = createOutputBuffer(device, 1);
    let compiled: ReturnType<typeof graph.compile> | undefined;
    let transposed: Float32Array | undefined;
    try {
      for (const [index, digest] of checkpoint.sha256.entries()) {
        const url = `${root}/depth-anything-small-${index}.f32`;
        const response = await fetch(url);
        expect(response.ok, url).toBe(true);
        const bytes = await response.arrayBuffer();
        const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
        expect(Array.from(hash, value => value.toString(16).padStart(2, '0')).join('')).toBe(
          digest
        );
        expect(bytes.byteLength).toBe(4 * checkpoint.bufferLengths[index]);
        const shard = readDepthFloats(bytes);
        if (index === projection.buffer) {
          transposed = Float32Array.from({length: rows * columns}, (_, element) => {
            const row = Math.floor(element / columns);
            const column = element % columns;
            return shard[projection.offset + column * rows + row];
          });
        }
        buffers.push(createInputBuffer(device, shard));
      }
      graph.add(
        new GPURasterMonocularDepth({
          device,
          grid: {width, height},
          image: [
            band(harness.floats(red)),
            band(harness.floats(green)),
            band(harness.floats(blue))
          ],
          weights: {
            buffers: buffers.map((buffer, index) =>
              importDepthBuffer(graph, `checkpoint-shard-${index}`, buffer, 'float32')
            )
          },
          output: {
            depth: importDepthBuffer(graph, 'checkpoint-depth', depthBuffer, 'float32'),
            status: {
              complete: importDepthBuffer(graph, 'checkpoint-status', statusBuffer, 'uint32')
            }
          }
        })
      );
      compiled = graph.compile();
      submitGraph(device, compiled, undefined);
      expect(await readUint32(statusBuffer, 1)).toEqual([1]);
      const expected = decodeDepthFloats(checkpoint.depth);
      const absoluteTolerance = 4e-3;
      const relativeTolerance = 2e-3;
      expectDepthClose(
        'Small depth',
        await readFloat32(depthBuffer, expected.length),
        expected,
        absoluteTolerance,
        relativeTolerance
      );

      if (!transposed) throw new Error('Checkpoint did not contain the projection shard');
      buffers[projection.buffer].write(
        transposed,
        projection.offset * Float32Array.BYTES_PER_ELEMENT
      );
      submitGraph(device, compiled, undefined);
      expect(await readUint32(statusBuffer, 1)).toEqual([1]);
      const corrupted = await readFloat32(depthBuffer, expected.length);
      expect(corrupted).toHaveLength(expected.length);
      expect(corrupted.every(Number.isFinite)).toBe(true);
      const errorRatio = Math.max(
        ...corrupted.map(
          (value, index) =>
            Math.abs(value - expected[index]) /
            (absoluteTolerance + relativeTolerance * Math.abs(expected[index]))
        )
      );
      expect(errorRatio, 'packed-only transpose must break checkpoint parity').toBeGreaterThan(1);
    } finally {
      compiled?.destroy();
      harness.destroy();
      for (const buffer of [...buffers, depthBuffer, statusBuffer]) buffer.destroy();
    }
  },
  180_000
);
