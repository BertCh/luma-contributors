// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {DECODE_STREAM_WGSL} from '../../../src/gpu-spatial-analysis/geometry-quantization/geometry-quantization-kernels';
import {
  getGPUGeometryQuantizationParameterValues,
  GPUGeometryQuantization
} from '../../../src/gpu-spatial-analysis/geometry-quantization/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CODEC_EXTENT,
  CODEC_FEATURES,
  computeGeometryQuantizationOracle,
  MIDPOINT_FEATURES,
  NESTED_RING_FEATURES,
  NOTCHED_SHELL_FEATURES,
  SHORT_EDGE_FEATURES,
  UNSAMPLED_GAPS_FEATURES,
  flattenFeatures,
  REVERSE_DISTANCE_EXTENT,
  REVERSE_DISTANCE_FEATURES
} from './geometry-quantization-oracle';
import {createCodecOutput, type CreateCodecView} from './geometry-quantization-test-utils';

const OUTPUT_SENTINEL = 0xbadf00d;
// A 16-byte view offset leaves a reachable prefix inside the aligned storage binding.
const PREFIX_WORDS = 4;
const VIEW_BYTE_OFFSET = PREFIX_WORDS * Uint32Array.BYTES_PER_ELEMENT;

function createFixture(
  device: Device,
  scene: ReturnType<typeof flattenFeatures>,
  extent: readonly [number, number, number, number],
  levels: readonly {bits: number; tolerance: number}[],
  options: {
    attachOversizedDecode?: boolean;
    compile?: (graph: GPUCommandGraph) => CompiledGPUCommandGraph;
  } = {}
) {
  const {attachOversizedDecode = false, compile = (graph: GPUCommandGraph) => graph.compile()} =
    options;
  const graph = new GPUCommandGraph(device, {id: 'geometry-quantization-test'});
  const resources: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; poison: Uint32Array}>();
  let compiled: CompiledGPUCommandGraph | undefined;
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  const destroy = () => {
    compiled?.destroy();
    parameters?.destroy();
    for (const buffer of resources) buffer.destroy();
  };
  try {
    const vertexCount = scene.positions.length / 2;
    const partCount = scene.partKinds.length;
    const featureCount = scene.featureOffsets.length - 1;
    const makeInput = (data: Uint32Array | Float32Array) => {
      const words = new Uint32Array(PREFIX_WORDS + data.length);
      words.fill(OUTPUT_SENTINEL, 0, PREFIX_WORDS);
      words.set(new Uint32Array(data.buffer, data.byteOffset, data.length), PREFIX_WORDS);
      const buffer = createInputBuffer(device, words);
      resources.push(buffer);
      return buffer;
    };
    const offsetView = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
      name: string,
      buffer: Buffer,
      format: Format,
      length: number
    ) => {
      const handle = graph.importBuffer(
        {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      return graph.createDataView(handle, {format, length, byteOffset: VIEW_BYTE_OFFSET});
    };
    const positions = makeInput(scene.positions);
    const featureOffsets = makeInput(scene.featureOffsets);
    const partOffsets = makeInput(scene.partOffsets);
    const partKinds = makeInput(scene.partKinds);
    const parameterBuffer = new GPUParameterBuffer(device, {
      id: 'parameters',
      format: 'float32',
      length: 4 + levels.length,
      values: getGPUGeometryQuantizationParameterValues({
        extent,
        tolerances: levels.map(level => level.tolerance)
      })
    });
    parameters = parameterBuffer;
    const makeOutput = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const components = format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
      const poison = new Uint32Array(PREFIX_WORDS + length * components).fill(OUTPUT_SENTINEL);
      const buffer = createOutputBuffer(device, poison.length);
      resources.push(buffer);
      outputs.set(name, {buffer, poison});
      return offsetView(name, buffer, format, length);
    };
    const view: CreateCodecView = (name, format, length) => {
      const isCapacity = /^(words|positions)-/.test(name);
      const capacity = isCapacity ? (attachOversizedDecode ? 65536 : length + 2) : length;
      return makeOutput(name, format, capacity);
    };
    const output = createCodecOutput(
      view,
      vertexCount,
      partCount,
      featureCount,
      levels.map(level => level.bits)
    );
    const sourceFeatureOffsets = offsetView(
      'featureOffsets',
      featureOffsets,
      'uint32',
      featureCount + 1
    );
    const parameterView = parameterBuffer.importToGraph(graph);
    graph.add(
      new GPUGeometryQuantization({
        positions: offsetView('input-positions', positions, 'float32x2', vertexCount),
        featureOffsets: sourceFeatureOffsets,
        partOffsets: offsetView('input-partOffsets', partOffsets, 'uint32', partCount + 1),
        partKinds: offsetView('partKinds', partKinds, 'uint32', partCount),
        parameters: parameterView,
        output
      })
    );
    if (attachOversizedDecode) {
      const [level] = output.levels;
      graph.add(
        new GPUGeometryQuantization({
          id: 'reuse-encode-views',
          mode: 'decode',
          bits: level.bits,
          featureOffsets: sourceFeatureOffsets,
          partOffsets: level.partOffsets,
          wordOffsets: level.wordOffsets,
          byteCounts: level.byteCounts,
          words: level.words,
          parameters: parameterView,
          output: {
            positions: level.positions,
            validity: makeOutput('reusedValidity', 'uint32', featureCount),
            sourceFeatureRows: makeOutput('reusedSourceRows', 'uint32', featureCount),
            status: {
              invalidCount: makeOutput('reusedInvalidCount', 'uint32', 1),
              complete: makeOutput('reusedComplete', 'uint32', 1)
            }
          }
        })
      );
    }
    const execution = compile(graph);
    compiled = execution;
    const readWords = async (name: string, length: number) =>
      Array.from(
        await readPackedBuffer(outputs.get(name)!.buffer, VIEW_BYTE_OFFSET, 'uint32', length)
      );
    const readFloats = async (name: string, length: number) =>
      Array.from(
        await readPackedBuffer(outputs.get(name)!.buffer, VIEW_BYTE_OFFSET, 'float32', length)
      );
    const expectSpareRows = async (name: string, liveWords: number) => {
      const {buffer, poison} = outputs.get(name)!;
      const spare = poison.length - PREFIX_WORDS - liveWords;
      if (spare === 0) return;
      const trailing = await readPackedBuffer(
        buffer,
        VIEW_BYTE_OFFSET + 4 * liveWords,
        'uint32',
        spare
      );
      expect(
        trailing.every(word => word === OUTPUT_SENTINEL),
        `spare rows of ${name}`
      ).toBe(true);
    };
    return {
      positions,
      featureOffsets,
      partOffsets,
      partKinds,
      parameters: parameterBuffer,
      submit() {
        for (const {buffer, poison} of outputs.values()) buffer.write(poison);
        submitGraph(device, execution, undefined);
      },
      readWords,
      async validateSentinels() {
        for (const [name, {buffer}] of outputs) {
          const prefix = await readUint32(buffer, PREFIX_WORDS);
          expect(prefix, `bound prefix of ${name}`).toEqual(
            Array(PREFIX_WORDS).fill(OUTPUT_SENTINEL)
          );
        }
      },
      async readLevel(index: number) {
        const wordsName = `words-${index}`;
        const positionsName = `positions-${index}`;
        const wordOffsets = await readWords(`wordOffsets-${index}`, featureCount + 1);
        const decodedOffsets = await readWords(`partOffsets-${index}`, partCount + 1);
        const totalWords = wordOffsets[featureCount];
        const totalPositions = decodedOffsets[partCount];
        await expectSpareRows(wordsName, totalWords);
        await expectSpareRows(positionsName, 2 * totalPositions);
        return {
          wordOffsets,
          partOffsets: decodedOffsets,
          byteCounts: await readWords(`byteCounts-${index}`, featureCount),
          words: totalWords > 0 ? await readWords(wordsName, totalWords) : [],
          positions: totalPositions > 0 ? await readFloats(positionsName, 2 * totalPositions) : [],
          errors: await readFloats(`errors-${index}`, 4 * featureCount)
        };
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

type CodecResult = ReturnType<typeof computeGeometryQuantizationOracle>;

function expectLevel(actual: CodecResult, reference: CodecResult): void {
  expect(actual.words).toEqual(reference.words);
  expect(actual.wordOffsets).toEqual(reference.wordOffsets);
  expect(actual.byteCounts).toEqual(reference.byteCounts);
  expect(actual.partOffsets).toEqual(reference.partOffsets);
  expect(actual.positions).toHaveLength(reference.positions.length);
  expect(actual.errors).toHaveLength(reference.errors.length);
  for (const [index, expected] of reference.positions.entries()) {
    expect(Math.abs(actual.positions[index] - expected)).toBeLessThanOrEqual(3e-5);
  }
  for (const [index, expected] of reference.errors.entries()) {
    if (Number.isNaN(expected)) {
      expect(actual.errors[index]).toBeNaN();
    } else {
      // Shoelace areas and segment lengths use float32 inside the GPU contributor.
      const tolerance = Math.max(2e-4, Math.abs(expected) * 2e-6);
      expect(Math.abs(actual.errors[index] - expected)).toBeLessThanOrEqual(tolerance);
    }
  }
}

it('round-trips multipart levels through GPU varints and rewrites reports on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = flattenFeatures(CODEC_FEATURES);
  const levels = [
    {bits: 16, tolerance: 0},
    {bits: 2, tolerance: 40}
  ];
  const fixture = createFixture(device, scene, CODEC_EXTENT, levels);
  try {
    fixture.submit();
    const checkLevels = async (
      tolerances: readonly number[],
      isValid?: (feature: number) => boolean
    ) => {
      for (const [index, level] of levels.entries()) {
        expectLevel(
          await fixture.readLevel(index),
          computeGeometryQuantizationOracle(
            CODEC_FEATURES,
            CODEC_EXTENT,
            level.bits,
            tolerances[index],
            isValid
          )
        );
      }
    };
    await checkLevels([0, 40]);
    expect(await fixture.readWords('sourceFeatureRows', 4)).toEqual([0, 1, 2, 3]);
    expect(await fixture.readWords('validity', 4)).toEqual([1, 1, 1, 1]);
    const checkStatus = async (invalidCount: number) => {
      const expected = {
        invalidCount,
        complete: Number(invalidCount === 0),
        approximation: 1,
        iterationCount: 1,
        iterationLimitReached: 0,
        converged: 1
      };
      for (const [name, value] of Object.entries(expected)) {
        expect(await fixture.readWords(name, 1), name).toEqual([value]);
      }
    };
    await checkStatus(0);

    // Reject one feature in the middle while changing the LoD of all later features.
    const invalidPosition = Float32Array.from(scene.positions);
    invalidPosition[8] = -1;
    fixture.positions.write(invalidPosition, VIEW_BYTE_OFFSET);
    fixture.parameters.write(
      getGPUGeometryQuantizationParameterValues({
        extent: CODEC_EXTENT,
        tolerances: [0, 1]
      })
    );
    fixture.submit();
    await checkLevels([0, 1], row => row !== 1);
    expect(await fixture.readWords('validity', 4)).toEqual([1, 0, 1, 1]);
    await checkStatus(1);

    // A malformed partition is unsafe to give to the simplifier or the decoder.
    fixture.featureOffsets.write(new Uint32Array([0, 2, 1, 4, 5]), VIEW_BYTE_OFFSET);
    fixture.submit();
    await checkLevels([0, 1], () => false);
    expect(await fixture.readWords('validity', 4)).toEqual([0, 0, 0, 0]);
    await checkStatus(4);

    // Raw GPU parameter writes bypass the packer, so validation also happens in the graph.
    fixture.featureOffsets.write(scene.featureOffsets, VIEW_BYTE_OFFSET);
    fixture.positions.write(scene.positions, VIEW_BYTE_OFFSET);
    fixture.parameters.write(new Float32Array([30, 0, 10, 255, 0, 40]));
    fixture.submit();
    await checkLevels([0, 40], () => false);
    await checkStatus(4);

    fixture.parameters.write(
      getGPUGeometryQuantizationParameterValues({
        extent: CODEC_EXTENT,
        tolerances: [0, 40]
      })
    );
    fixture.submit();
    await checkLevels([0, 40]);
    expect(await fixture.readWords('validity', 4)).toEqual([1, 1, 1, 1]);
    expect(await fixture.readWords('sourceFeatureRows', 4)).toEqual([0, 1, 2, 3]);
    await checkStatus(0);
    await fixture.validateSentinels();
  } finally {
    fixture.destroy();
  }
});

it('measures the interior of the rebuilt line against all parts of its source feature', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extent = REVERSE_DISTANCE_EXTENT;
  const fixture = createFixture(device, flattenFeatures(REVERSE_DISTANCE_FEATURES), extent, [
    {bits: 1, tolerance: 0}
  ]);
  try {
    fixture.submit();
    const actual = await fixture.readLevel(0);
    expectLevel(actual, computeGeometryQuantizationOracle(REVERSE_DISTANCE_FEATURES, extent, 1, 0));
    expect(actual.errors[0]).toBeCloseTo(1.25, 5);
    expect(actual.errors[1]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('rejects an oversized feature without dropping a small following feature', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const features = [
    [{kind: 'line', vertices: Array.from({length: 33}, (_, index) => [index, 0] as const)}],
    [{kind: 'point', vertices: [[255, 255]]}]
  ] as const;
  const fixture = createFixture(device, flattenFeatures(features), CODEC_EXTENT, [
    {bits: 16, tolerance: 0}
  ]);
  try {
    fixture.submit();
    expectLevel(
      await fixture.readLevel(0),
      computeGeometryQuantizationOracle(features, CODEC_EXTENT, 16, 0, row => row === 1)
    );
    expect(await fixture.readWords('validity', 2)).toEqual([0, 1]);
    expect(await fixture.readWords('invalidCount', 1)).toEqual([1]);
    expect(await fixture.readWords('complete', 1)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('decodes saved words without source positions and isolates a malformed feature', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'saved-vector-stream'});
  const buffers: Buffer[] = [];
  const input = (data: Uint32Array | Float32Array) => {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return buffer;
  };
  const output = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const featureOffsets = input(new Uint32Array([0, 1, 2]));
    const partOffsets = input(new Uint32Array([0, 1, 2]));
    const wordOffsets = input(new Uint32Array([0, 1, 2]));
    const byteCounts = input(new Uint32Array([2, 2]));
    const words = input(new Uint32Array([0x00000402, 0x00000606]));
    const parameters = input(new Float32Array([0, 0, 255, 255]));
    const positions = output(4);
    const validity = output(2);
    const sourceRows = output(2);
    const invalidCount = output(1);
    const complete = output(1);
    graph.add(
      new GPUGeometryQuantization({
        mode: 'decode',
        bits: 8,
        featureOffsets: importGraphBuffer(graph, 'feature-offsets', featureOffsets, 'uint32', 3),
        partOffsets: importGraphBuffer(graph, 'part-offsets', partOffsets, 'uint32', 3),
        wordOffsets: importGraphBuffer(graph, 'word-offsets', wordOffsets, 'uint32', 3),
        byteCounts: importGraphBuffer(graph, 'byte-counts', byteCounts, 'uint32', 2),
        words: importGraphBuffer(graph, 'words', words, 'uint32', 2),
        parameters: importGraphBuffer(graph, 'bounds', parameters, 'float32', 4),
        output: {
          positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', 2),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 2),
          sourceFeatureRows: importGraphBuffer(graph, 'source-rows', sourceRows, 'uint32', 2),
          status: {
            invalidCount: importGraphBuffer(graph, 'invalid-count', invalidCount, 'uint32', 1),
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32', 1)
          }
        }
      })
    );
    const execution = graph.compile();
    compiled = execution;
    const replay = async (
      secondWord: number,
      secondByteCount: number,
      expectedValidity: number[]
    ) => {
      words.write(new Uint32Array([0x00000402, secondWord]));
      byteCounts.write(new Uint32Array([2, secondByteCount]));
      positions.write(new Float32Array([-9, -9, -9, -9]));
      for (const buffer of [validity, sourceRows, invalidCount, complete]) {
        buffer.write(new Uint32Array(buffer.byteLength / 4).fill(OUTPUT_SENTINEL));
      }
      submitGraph(device, execution, undefined);
      const expectedPositions = [
        ...(expectedValidity[0] ? [1, 2] : [-9, -9]),
        ...(expectedValidity[1] ? [3, 3] : [-9, -9])
      ];
      for (const [index, value] of (await readFloat32(positions)).entries()) {
        expect(value).toBeCloseTo(expectedPositions[index], 5);
      }
      const rejected = expectedValidity.filter(value => value === 0).length;
      expect(await readUint32(validity)).toEqual(expectedValidity);
      expect(await readUint32(sourceRows)).toEqual([0, 1]);
      expect(await readUint32(invalidCount)).toEqual([rejected]);
      expect(await readUint32(complete)).toEqual([Number(rejected === 0)]);
    };
    await replay(0x00000606, 2, [1, 1]);
    await replay(0x00fe03fe, 3, [1, 0]); // Truncated multi-byte y.
    await replay(0x00010606, 2, [1, 0]); // Nonzero padding.
    await replay(0x00010606, 3, [1, 0]); // Unconsumed third byte.
    partOffsets.write(new Uint32Array([0, 1, 3]));
    await replay(0x00000606, 2, [0, 0]);
    partOffsets.write(new Uint32Array([0, 1, 2]));
    await replay(0x00000606, 2, [1, 1]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it('packs independent word and vertex prefixes across a scan block boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const features = Array.from({length: 257}, (_, row) => {
    const coordinate = row % 2 === 0 ? 255 : 0;
    return [{kind: 'point', vertices: [[coordinate, coordinate]]}] as const;
  });
  const fixture = createFixture(device, flattenFeatures(features), CODEC_EXTENT, [
    {bits: 16, tolerance: 0}
  ]);
  try {
    fixture.submit();
    const actual = await fixture.readLevel(0);
    expectLevel(actual, computeGeometryQuantizationOracle(features, CODEC_EXTENT, 16, 0));
    expect(actual.wordOffsets.slice(-3)).toEqual([383, 384, 386]);
    expect(actual.partOffsets.slice(-3)).toEqual([255, 256, 257]);
    expect(await fixture.readWords('complete', 1)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('measures three interior half-unit gaps between source parts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extent = [0, 0, 8, 1] as const;
  const fixture = createFixture(device, flattenFeatures(UNSAMPLED_GAPS_FEATURES), extent, [
    {bits: 1, tolerance: 0}
  ]);
  try {
    fixture.submit();
    const actual = await fixture.readLevel(0);
    expectLevel(actual, computeGeometryQuantizationOracle(UNSAMPLED_GAPS_FEATURES, extent, 1, 0));
    expect(actual.errors[0]).toBeCloseTo(0.5, 5);
    expect(actual.errors[0]).toBeGreaterThan(0.25);
  } finally {
    fixture.destroy();
  }
});

it('retains area and length changes smaller than one float32 unit in the part totals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixtures = [
    {
      features: NOTCHED_SHELL_FEATURES,
      extent: [0, 0, 4095, 4095],
      bits: 12,
      column: 2,
      change: 0.125
    },
    {
      features: SHORT_EDGE_FEATURES,
      extent: [0, 0, 65535, 65535],
      bits: 16,
      column: 3,
      change: -(2 ** -10)
    }
  ] as const;
  for (const {features, extent, bits, column, change} of fixtures) {
    const fixture = createFixture(device, flattenFeatures(features), extent, [
      {bits, tolerance: 0}
    ]);
    try {
      fixture.submit();
      const actual = await fixture.readLevel(0);
      expectLevel(actual, computeGeometryQuantizationOracle(features, extent, bits, 0));
      expect(actual.errors[column]).toBeCloseTo(change, 7);
    } finally {
      fixture.destroy();
    }
  }
});

it('encodes a half-grid tie and its adjacent float32 values on the correct side', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(
    device,
    flattenFeatures(MIDPOINT_FEATURES),
    [-3, 0, 5, 1],
    [{bits: 1, tolerance: 0}]
  );
  try {
    fixture.submit();
    const actual = await fixture.readLevel(0);
    expect(actual.words).toEqual([0, 2, 2]);
    expect(actual.positions).toEqual([-3, 0, 5, 0, 5, 0]);
  } finally {
    fixture.destroy();
  }
});

it('retains a nested minimum ring as the tolerance increases at fixed bits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extent = [0, 0, 3, 3] as const;
  const fixture = createFixture(device, flattenFeatures(NESTED_RING_FEATURES), extent, [
    {bits: 2, tolerance: 0.25},
    {bits: 2, tolerance: 3}
  ]);
  try {
    fixture.submit();
    const detailed = await fixture.readLevel(0);
    const sparse = await fixture.readLevel(1);
    expectLevel(detailed, computeGeometryQuantizationOracle(NESTED_RING_FEATURES, extent, 2, 0.25));
    expectLevel(sparse, computeGeometryQuantizationOracle(NESTED_RING_FEATURES, extent, 2, 3));
    expect(detailed.partOffsets).toEqual([0, 5]);
    expect(sparse.partOffsets).toEqual([0, 4]);
    expect(sparse.positions).toEqual([
      ...detailed.positions.slice(0, 6),
      ...detailed.positions.slice(-2)
    ]);
  } finally {
    fixture.destroy();
  }
});

it('passes original oversized encode views directly to decode and keeps spare rows intact', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(
    device,
    flattenFeatures([[{kind: 'point', vertices: [[1, 2]]}]]),
    CODEC_EXTENT,
    [{bits: 8, tolerance: 0}],
    {attachOversizedDecode: true}
  );
  try {
    fixture.submit();
    const encoded = await fixture.readLevel(0);
    expect(encoded.wordOffsets).toEqual([0, 1]);
    expect(encoded.words).toEqual([0x00000402]);
    expect(encoded.positions[0]).toBeCloseTo(1, 6);
    expect(encoded.positions[1]).toBeCloseTo(2, 6);
    expect(await fixture.readWords('reusedValidity', 1)).toEqual([1]);
    expect(await fixture.readWords('reusedSourceRows', 1)).toEqual([0]);
    expect(await fixture.readWords('reusedComplete', 1)).toEqual([1]);
    expect(await fixture.readWords('reusedInvalidCount', 1)).toEqual([0]);
    await fixture.validateSentinels();
  } finally {
    fixture.destroy();
  }
});

it('keeps a tiny normal singleton distance when its square would underflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const distance = 2 ** -80;
  const fixture = createFixture(
    device,
    flattenFeatures([[{kind: 'point', vertices: [[distance, 0]]}]]),
    [0, 0, 1, 1],
    [{bits: 1, tolerance: 0}]
  );
  try {
    fixture.submit();
    const actual = (await fixture.readLevel(0)).errors[0];
    expect(actual / distance).toBeCloseTo(1, 6);
  } finally {
    fixture.destroy();
  }
});

it('stops the varint reader at the logical byte limit even when the next byte is addressable', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'varint-byte-limit'});
  const resources: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    // FE 03 is a valid 510 (zigzag for +255) if both bytes are readable.
    const words = createInputBuffer(device, new Uint32Array([0x000003fe]));
    resources.push(words);
    const parameters = createInputBuffer(device, new Float32Array([0, 0, 255, 255]));
    resources.push(parameters);
    const result = createOutputBuffer(device, 2);
    resources.push(result);
    const bindings = [
      getWGSLKernelBinding('codecWords', importGraphBuffer(graph, 'words', words, 'uint32', 1)),
      getWGSLKernelBinding(
        'parameters',
        importGraphBuffer(graph, 'grid', parameters, 'float32', 4)
      ),
      getWGSLKernelBinding(
        'observed',
        importGraphBuffer(graph, 'results', result, 'uint32', 2),
        'read_write'
      )
    ];
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'call-bounded-varint',
        operation: 'GPUGeometryQuantization',
        invocationCount: 1,
        bindings,
        declarations: `override GRID_MAXIMUM: u32;\n${DECODE_STREAM_WGSL}`,
        constants: {GRID_MAXIMUM: 255, VARINT_BYTE_LIMIT: 2},
        body: /* wgsl */ `
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  var cursor = 0u;
  let decoded = readVarint(0u, 1u, &cursor);
  observed[observedOffset] = u32(decoded.valid || !validExtent(minimum, maximum));
  observed[observedOffset + 1u] = cursor;`
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(result)).toEqual([0, 1]);
  } finally {
    compiled?.destroy();
    for (const buffer of resources) buffer.destroy();
  }
});

it('releases imported fixture buffers when graph compilation fails', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    expect(() =>
      createFixture(
        device,
        flattenFeatures([[{kind: 'point', vertices: [[1, 2]]}]]),
        CODEC_EXTENT,
        [{bits: 8, tolerance: 0}],
        {
          compile: () => {
            throw new Error('fixture compile failure');
          }
        }
      )
    ).toThrow('fixture compile failure');
    const buffers = createBuffer.mock.results.flatMap(result =>
      result.type === 'return' ? [result.value] : []
    );
    expect(buffers.length).toBeGreaterThan(4);
    expect(buffers.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    createBuffer.mockRestore();
  }
});
