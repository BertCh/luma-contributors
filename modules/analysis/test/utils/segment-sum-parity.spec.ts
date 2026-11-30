// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {recordWGSLKernelNodes} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createSegmentSumNode} from '../../src/analysis-core/kernels/sorted-segment-sums';
import {createInputBuffer, createOutputBuffer, submitGraph} from './gpu-contributor-test-utils';
import {AnalysisRig} from '../gpu-spatial-analysis/catchment-accessibility/rig';
import {requireTestDevice} from './require-test-device';

const WORKGROUP_SIZE = 256;

/** Small deterministic generator so failures reproduce. */
function createRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/** Reference with the documented order: lane-strided partials, then the stride 128..1 tree. */
function sumSegmentsOnCpu(values: Float32Array, offsets: Uint32Array): Float32Array {
  const output = new Float32Array(offsets.length - 1);
  const scratch = new Float32Array(WORKGROUP_SIZE);
  for (let segment = 0; segment < output.length; segment++) {
    const end = Math.min(offsets[segment + 1], values.length);
    for (let lane = 0; lane < WORKGROUP_SIZE; lane++) {
      let partial = 0;
      for (let row = offsets[segment] + lane; row < end; row += WORKGROUP_SIZE) {
        partial = Math.fround(partial + values[row]);
      }
      scratch[lane] = partial;
    }
    for (let stride = WORKGROUP_SIZE / 2; stride > 0; stride >>= 1) {
      for (let lane = 0; lane < stride; lane++) {
        scratch[lane] = Math.fround(scratch[lane] + scratch[lane + stride]);
      }
    }
    output[segment] = scratch[0];
  }
  return output;
}

function createCase(segmentCount: number, seed: number) {
  const random = createRandom(seed);
  const offsets = new Uint32Array(segmentCount + 1);
  const lengths = new Uint32Array(segmentCount);
  for (let segment = 0; segment < segmentCount; segment++) {
    const draw = random();
    // About 25% empty segments, a few mid-sized, one large segment in the middle.
    lengths[segment] = draw < 0.25 ? 0 : draw < 0.95 ? Math.floor(random() * 12) + 1 : 700;
  }
  lengths[Math.floor(segmentCount / 2)] = 50000;
  for (let segment = 0; segment < segmentCount; segment++) {
    offsets[segment + 1] = offsets[segment] + lengths[segment];
  }
  const values = new Float32Array(offsets[segmentCount]);
  for (let row = 0; row < values.length; row++) {
    values[row] = (random() - 0.5) * 2 ** Math.floor(random() * 20 - 8);
  }
  // NaN in a populated segment propagates to its sum.
  const nanSegment = Math.floor(segmentCount / 3);
  if (lengths[nanSegment] > 0) {
    values[offsets[nanSegment]] = Number.NaN;
  } else {
    lengths[nanSegment] = 0;
  }
  return {offsets, values, nanSegment, nanPopulated: lengths[nanSegment] > 0};
}

async function runSegmentSum(
  device: Device,
  testCase: ReturnType<typeof createCase>
): Promise<{bits: Uint32Array; nodeCount: number; milliseconds: number}> {
  const {offsets, values} = testCase;
  const segmentCount = offsets.length - 1;
  const graph = new GPUCommandGraph(device, {id: `segment-sum`});
  const inputBuffer = createInputBuffer(device, values.length ? values : new Float32Array(1));
  const offsetBuffer = createInputBuffer(device, offsets);
  const outputBuffer = createOutputBuffer(device, segmentCount);
  const node = createSegmentSumNode(graph, {
    id: 'sum',
    operation: 'SegmentSumParity',
    segmentCount,
    input: importGraphBuffer(graph, 'input', inputBuffer, 'float32', values.length),
    segmentOffsets: importGraphBuffer(graph, 'offsets', offsetBuffer, 'uint32', offsets.length),
    output: importGraphBuffer(graph, 'output', outputBuffer, 'float32', segmentCount)
  });
  graph.add(node);
  const compiled = graph.compile();
  const start = performance.now();
  submitGraph(device, compiled, undefined);
  const bytes = await outputBuffer.readAsync();
  const milliseconds = performance.now() - start;
  const bits = new Uint32Array(
    bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + segmentCount * 4)
  );
  compiled.destroy();
  inputBuffer.destroy();
  offsetBuffer.destroy();
  outputBuffer.destroy();
  return {bits, nodeCount: 1, milliseconds};
}

function expectSameBits(actual: Uint32Array, expected: Float32Array): void {
  const expectedBits = new Uint32Array(expected.buffer);
  const actualFloats = new Float32Array(actual.buffer);
  let mismatches = 0;
  for (let index = 0; index < expected.length; index++) {
    const bothNaN = Number.isNaN(actualFloats[index]) && Number.isNaN(expected[index]);
    if (!bothNaN && actual[index] !== expectedBits[index]) mismatches++;
  }
  expect(mismatches, 'segments whose f32 bits differ').toBe(0);
}

it('createSegmentSumNode: matches the CPU order bit for bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testCase = createCase(3000, 7);
  const result = await runSegmentSum(device, testCase);
  expectSameBits(result.bits, sumSegmentsOnCpu(testCase.values, testCase.offsets));
  const sums = new Float32Array(result.bits.buffer);
  if (testCase.nanPopulated) expect(Number.isNaN(sums[testCase.nanSegment])).toBe(true);
  // Empty segments are exactly +0.
  for (let segment = 0; segment < sums.length; segment++) {
    if (testCase.offsets[segment] === testCase.offsets[segment + 1]) {
      expect(result.bits[segment]).toBe(0);
    }
  }
});

it('createSegmentSumNode: above 65535 segments stays correct', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testCase = createCase(70000, 11);
  const result = await runSegmentSum(device, testCase);
  expectSameBits(result.bits, sumSegmentsOnCpu(testCase.values, testCase.offsets));
});

it('createSegmentSumNode: offsets beyond the input stay clamped', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = createCase(50, 3);
  // Last segment end runs past the input, as an excluded-key offset can.
  const offsets = Uint32Array.from(base.offsets);
  offsets[offsets.length - 1] += 1000;
  const result = await runSegmentSum(device, {...base, offsets});
  expectSameBits(result.bits, sumSegmentsOnCpu(base.values, offsets));
});

it.each([
  false,
  true
])('preserves fixed-order words and spare output around offset subviews, recording=%s', async recording => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  try {
    if (recording) recordWGSLKernelNodes(rig.graph);
    const values = Float32Array.of(-0, 0, 1e20, -1e20, 3.5);
    const offsets = Uint32Array.of(0, 2, 2, 5);
    const inputStorage = rig.input(Float32Array.of(99, ...values, 99), 'float32');
    const offsetStorage = rig.input(Uint32Array.of(99, ...offsets, 99), 'uint32');
    const outputStorage = rig.output('uint32', 6);
    const input = rig.graph.createDataView(inputStorage.buffer, {
      format: 'float32',
      length: values.length,
      byteOffset: 4
    });
    const segmentOffsets = rig.graph.createDataView(offsetStorage.buffer, {
      format: 'uint32',
      length: offsets.length + 1,
      byteOffset: 4
    });
    const output = rig.graph.createDataView(outputStorage.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 4
    });
    const segmentCount = offsets.length - 1;
    rig.run({
      getCommandNodes: graph => [
        createSegmentSumNode(graph, {
          id: 'sum',
          operation: 'SegmentSumParity',
          input,
          segmentOffsets,
          output,
          segmentCount
        })
      ]
    });
    const expected = new Uint32Array(sumSegmentsOnCpu(values, offsets).buffer);
    expect(await rig.readUint(outputStorage)).toEqual([
      0x7f7f7f7f,
      ...expected,
      0x7f7f7f7f,
      0x7f7f7f7f
    ]);
  } finally {
    rig.destroy();
  }
});
