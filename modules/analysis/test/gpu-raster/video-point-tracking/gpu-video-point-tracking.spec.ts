// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import {
  GPUVideoPointTracking,
  getBootsTapirWeightLayout,
  type BootsTapirGrid
} from '../../../src/raster-analysis/video-point-tracking/index';
import {
  BOOTS_TAPIR_GELU_WGSL,
  featureSamplingWGSL,
  localCorrelationWGSL
} from '../../../src/raster-analysis/video-point-tracking/video-point-tracking-kernels';
import {createVideoPointTrackingHeatmapNodes} from '../../../src/raster-analysis/video-point-tracking/video-point-tracking-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  BOOTS_TAPIR_PYTORCH_FIXTURE,
  createAsymmetricBootsTapirVideo
} from './bootstapir-pytorch-fixture';
import {
  FRAME_COUNT,
  MODEL_AXIS,
  QUERIES,
  SOURCE_HEIGHT,
  SOURCE_WIDTH,
  SPARSE_TENSORS,
  referenceHeatmapPosition,
  referenceSparseBootsTapir,
  roundedTieHeatmap
} from './bootstapir-reference';

type SparseWeights = Readonly<Record<string, readonly (readonly [number, number])[]>>;
const MIXER_DELTA_BIAS = 'torch_pips_mixer.linear_1.bias';
const COST_OCCLUSION_BIAS = 'torch_cost_volume_track_mods.occ_out.bias';

function expectClose(actual: number[], expected: readonly number[], tolerance: number): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(Number.isNaN(actual[index]), `row ${index}`).toBe(true);
    } else {
      expect(
        Number.isFinite(actual[index]),
        `row ${index}: expected ${value}, got ${actual[index]}`
      ).toBe(true);
      expect(Math.abs(actual[index] - value), `row ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

function createHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function importHandle(name: string, buffer: Buffer) {
    buffers.push(buffer);
    return graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
  }
  function floatInput(name: string, values: Float32Array) {
    const buffer = createInputBuffer(device, values);
    return {
      buffer,
      view: graph.createDataView(importHandle(name, buffer), {
        format: 'float32',
        length: values.length
      })
    };
  }
  function destination<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length);
    return {buffer, view: graph.createDataView(importHandle(name, buffer), {format, length})};
  }
  return {
    graph,
    importHandle,
    floatInput,
    destination,
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy() {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

type Harness = ReturnType<typeof createHarness>;

async function withGraph(work: (harness: Harness) => Promise<void>): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    await work(harness);
  } finally {
    harness.destroy();
  }
}

function addTracking(
  harness: Harness,
  props: {
    grid: BootsTapirGrid;
    initialGrid: BootsTapirGrid;
    refinementGrids?: readonly BootsTapirGrid[];
    frameCount: number;
    queries: readonly number[];
    video?: Float32Array;
    weights: SparseWeights;
    maximumIterations: number;
  }
) {
  const {graph, importHandle, floatInput, destination} = harness;
  const {device} = graph;
  const {tensors} = getBootsTapirWeightLayout();
  // Every untouched tensor is a read-only slice of this one fixed 9 MiB zero slab.
  const sharedLength = 2_359_296;
  const shared = importHandle(
    'zero-weights',
    createInputBuffer(device, new Float32Array(sharedLength))
  );
  const weightBuffers: Record<string, Buffer> = {};
  const weights = Object.fromEntries(
    Object.entries(tensors).map(([name, shape]) => {
      const length = shape.reduce((product, axis) => product * axis);
      const nonzeros = props.weights[name];
      if (nonzeros) {
        const offsetWords = name === 'torch_pips_mixer.linear.weight' ? 1 : 0;
        const values = new Float32Array(length + offsetWords);
        for (const [index, value] of nonzeros) values[index + offsetWords] = value;
        const buffer = createInputBuffer(device, values);
        weightBuffers[name] = buffer;
        const handle = importHandle(name, buffer);
        return [
          name,
          graph.createDataView(handle, {format: 'float32', length, byteOffset: offsetWords * 4})
        ];
      }
      expect(length).toBeLessThanOrEqual(sharedLength);
      return [name, graph.createDataView(shared, {format: 'float32', length})];
    })
  );
  const pixelCount = props.grid.width * props.grid.height * props.frameCount;
  const video = floatInput('video', props.video ?? new Float32Array(pixelCount * 3)).view;
  const queries = floatInput('queries', new Float32Array(props.queries));
  const maskBuffer = createInputBuffer(device, new Uint32Array(pixelCount).fill(1));
  const mask = graph.createDataView(importHandle('mask', maskBuffer), {
    format: 'uint32',
    length: pixelCount
  });
  const queryCount = props.queries.length / 3;
  const rowCount = queryCount * props.frameCount;
  const positions = destination('positions', 'float32', rowCount * 2);
  const occlusion = destination('occlusion', 'float32', rowCount);
  const expectedDistance = destination('expected-distance', 'float32', rowCount);
  const validity = destination('validity', 'uint32', rowCount);
  const complete = destination('complete', 'uint32', 1);
  const rounds = destination('rounds', 'uint32', 1);
  const limited = destination('limited', 'uint32', 1);
  graph.add(
    new GPUVideoPointTracking({
      ...props,
      device,
      video,
      mask,
      queries: queries.view,
      weights,
      queryCount,
      output: {
        positions: positions.view,
        occlusion: occlusion.view,
        expectedDistance: expectedDistance.view,
        validity: validity.view,
        status: {
          complete: complete.view,
          iterationCount: rounds.view,
          iterationLimitReached: limited.view
        }
      }
    })
  );
  return {
    queryBuffer: queries.buffer,
    maskBuffer,
    weightBuffers,
    async read() {
      const [
        positionsResult,
        occlusionResult,
        distanceResult,
        validityResult,
        completeResult,
        roundsResult,
        limitedResult
      ] = await Promise.all([
        readFloat32(positions.buffer),
        readFloat32(occlusion.buffer),
        readFloat32(expectedDistance.buffer),
        readUint32(validity.buffer),
        readUint32(complete.buffer),
        readUint32(rounds.buffer),
        readUint32(limited.buffer)
      ]);
      return {
        positions: positionsResult,
        occlusion: occlusionResult,
        expectedDistance: distanceResult,
        validity: validityResult,
        status: [completeResult[0], roundsResult[0], limitedResult[0]]
      };
    }
  };
}

it('uses the first rounded softmax peak when the raw-logit winner is six cells away', async () => {
  await withGraph(async ({graph, floatInput, destination, submit}) => {
    const scores = roundedTieHeatmap();
    const result = destination('trajectories', 'float32', 8);
    graph.add(
      createVideoPointTrackingHeatmapNodes(graph, 'rounded-peak', {
        width: 8,
        height: 2,
        videoWidth: 8,
        videoHeight: 2,
        frameCount: 2,
        scores: floatInput('scores', Float32Array.from([...scores, ...scores])).view,
        logits: floatInput('logits', new Float32Array(4)).view,
        preparedQueries: floatInput('prepared-queries', Float32Array.of(1, 3.5, 1.5, 1)).view,
        destination: result.view
      })
    );
    submit();
    const expected = referenceHeatmapPosition(scores, 8, 2);
    expect(expected[0]).toBeLessThan(0.51);
    expectClose(await readFloat32(result.buffer), [...expected, 0, 0, 3.5, 1.5, 0, 0], 1e-5);
  });
});

it('samples a rectangular model feature map in independent raster axes', async () => {
  await withGraph(async ({graph, floatInput, destination, submit}) => {
    const width = 4;
    const height = 2;
    const channels = 128;
    const features = new Float32Array(width * height * channels);
    features.set([0, 0, 1, 1, 0, 0, 1, 1]);
    const descriptors = new Float32Array(channels);
    descriptors[0] = 1;
    const patches = destination('patches', 'float32', 49);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'rectangular-patch',
        operation: 'video-point-tracking',
        bindings: [
          getWGSLKernelBinding('source', floatInput('features', features).view),
          getWGSLKernelBinding('state', floatInput('state', Float32Array.of(1.5, 0.5, 0, 0)).view),
          getWGSLKernelBinding('descriptors', floatInput('descriptors', descriptors).view),
          getWGSLKernelBinding('destination', patches.view, 'read_write')
        ],
        invocationCount: 49,
        declarations: IS_FINITE_VALUE_WGSL + featureSamplingWGSL(width, height, channels),
        body: localCorrelationWGSL(width, height, channels, 1, width, height, 0, false)
      })
    );
    submit();
    const values = await readFloat32(patches.buffer);
    expect(values.slice(24, 26)).toEqual([0, 1]);
  });
});

it('keeps GELU finite at the mixer normalization extremes', async () => {
  await withGraph(async ({graph, floatInput, destination, submit}) => {
    const input = Float32Array.of(-22.5, -8, -1, 0, 1, 8, 22.5, NaN);
    const result = destination('gelu', 'float32', input.length);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'bootstapir-gelu',
        operation: 'video-point-tracking',
        bindings: [
          getWGSLKernelBinding('source', floatInput('gelu-input', input).view),
          getWGSLKernelBinding('destination', result.view, 'read_write')
        ],
        invocationCount: input.length,
        declarations: BOOTS_TAPIR_GELU_WGSL,
        body: 'destination[destinationOffset + index] = activateBootsTapirGelu(source[sourceOffset + index]);'
      })
    );
    submit();
    expectClose(
      await readFloat32(result.buffer),
      [0, 0, -0.158808, 0, 0.841192, 8, 22.5, NaN],
      2e-5
    );
  });
});

it('matches the pinned PyTorch graph on asymmetric video with an active final mixer block', async () => {
  await withGraph(async harness => {
    const fixture = BOOTS_TAPIR_PYTORCH_FIXTURE;
    const grid = {width: fixture.axis, height: fixture.axis};
    const tracking = addTracking(harness, {
      grid,
      initialGrid: grid,
      frameCount: fixture.frameCount,
      queries: fixture.queries,
      video: createAsymmetricBootsTapirVideo(),
      weights: fixture.weights,
      maximumIterations: 4
    });
    harness.submit();
    const actual = await tracking.read();
    expectClose(actual.positions, fixture.positions, 2e-3);
    expectClose(actual.occlusion, fixture.occlusion, 2e-3);
    expectClose(actual.expectedDistance, fixture.expectedDistance, 2e-3);
    expect(actual.validity).toEqual([1, 1, 1, 1]);
    expect(actual.status).toEqual([1, 4, 0]);
  });
}, 120_000);

it('matches sparse temporal refinement and rewrites input validity and status on replay', async () => {
  await withGraph(async harness => {
    const maximumIterations = 4;
    const tracking = addTracking(harness, {
      grid: {width: SOURCE_WIDTH, height: SOURCE_HEIGHT},
      initialGrid: {width: MODEL_AXIS, height: MODEL_AXIS},
      frameCount: FRAME_COUNT,
      queries: QUERIES,
      weights: SPARSE_TENSORS,
      maximumIterations
    });
    async function expectReference(seedQueries: number[], certificate: number): Promise<void> {
      const expected = referenceSparseBootsTapir(seedQueries, maximumIterations);
      const actual = await tracking.read();
      expectClose(actual.positions, expected.positions, 2e-3);
      expectClose(actual.occlusion, expected.occlusion, 2e-5);
      expectClose(actual.expectedDistance, expected.expectedDistance, 2e-5);
      expect(actual.validity).toEqual(expected.validity);
      expect(actual.status).toEqual([certificate, maximumIterations, 0]);
    }

    harness.submit();
    await expectReference(QUERIES, 1);
    const invalidQuery = [...QUERIES];
    invalidQuery[3] = 1.5;
    tracking.queryBuffer.write(new Float32Array(invalidQuery));
    harness.submit();
    await expectReference(invalidQuery, 0);

    tracking.queryBuffer.write(new Float32Array(QUERIES));
    tracking.maskBuffer.write(new Uint32Array([0]));
    harness.submit();
    const invalidClip = await tracking.read();
    expect(invalidClip.validity).toEqual(new Array(6).fill(0));
    expect(invalidClip.positions.every(Number.isNaN)).toBe(true);
    expect(invalidClip.status).toEqual([0, maximumIterations, 0]);

    tracking.maskBuffer.write(new Uint32Array([1]));
    harness.submit();
    await expectReference(QUERIES, 1);
  });
}, 120_000);

it('records a descriptor-only neural failure on a partial run and resets the evidence on replay', async () => {
  await withGraph(async harness => {
    const grid = {width: 16, height: 16};
    const tracking = addTracking(harness, {
      grid,
      initialGrid: grid,
      frameCount: 1,
      queries: [0, 5, 6],
      weights: {[MIXER_DELTA_BIAS]: []},
      maximumIterations: 1
    });
    tracking.weightBuffers[MIXER_DELTA_BIAS].write(Float32Array.of(NaN), 4 * 4);
    harness.submit();
    const invalid = await tracking.read();
    expect(invalid.positions.every(Number.isNaN)).toBe(true);
    expect(invalid.occlusion.every(Number.isNaN)).toBe(true);
    expect(invalid.expectedDistance.every(Number.isNaN)).toBe(true);
    expect(invalid.validity).toEqual([0]);
    expect(invalid.status).toEqual([0, 1, 1]);

    tracking.weightBuffers[MIXER_DELTA_BIAS].write(Float32Array.of(0), 4 * 4);
    harness.submit();
    expect(await tracking.read()).toEqual({
      positions: [6, 5],
      occlusion: [0],
      expectedDistance: [0],
      validity: [1],
      status: [0, 1, 1]
    });
  });
}, 120_000);

it.each([
  0, 5
])('publishes the budgeted trajectory, mean and status after %s rounds', async maximumIterations => {
  await withGraph(async harness => {
    const grid = {width: 32, height: 16};
    const initialGrid = {width: 16, height: 16};
    const tracking = addTracking(harness, {
      grid,
      initialGrid,
      refinementGrids: [initialGrid, grid],
      frameCount: 1,
      queries: [0, 5, 6],
      weights: {
        [MIXER_DELTA_BIAS]: [
          [0, 1],
          [2, 1]
        ],
        [COST_OCCLUSION_BIAS]: []
      },
      maximumIterations
    });
    harness.submit();
    const actual = await tracking.read();
    expect(actual).toEqual({
      positions: [maximumIterations === 0 ? 6 : 14.5, 5],
      occlusion: [maximumIterations === 0 ? 0 : 2.5],
      expectedDistance: [0],
      validity: [1],
      status: [0, maximumIterations, 1]
    });

    if (maximumIterations === 5) {
      // Above the documented safe terminal component magnitude, a float32 sum can overflow.
      tracking.weightBuffers[COST_OCCLUSION_BIAS].write(Float32Array.of(2e38), 0);
      harness.submit();
      const overflow = await tracking.read();
      expect(overflow.positions.every(Number.isNaN)).toBe(true);
      expect(overflow.occlusion.every(Number.isNaN)).toBe(true);
      expect(overflow.validity).toEqual([0]);
      expect(overflow.status).toEqual([0, 5, 1]);
    }
  });
}, 120_000);
