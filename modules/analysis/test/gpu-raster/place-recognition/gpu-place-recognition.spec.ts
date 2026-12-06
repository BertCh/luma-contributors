// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {packGPUFrameStamp} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPlaceRecognition,
  getGPUPlaceRecognitionParameterValues,
  GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT,
  GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT
} from '../../../src/raster-analysis/place-recognition/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../src/testing/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {
  PlaceRecognitionReference,
  type ReferenceFrame,
  type ReferencePatches,
  type ReferenceWhitening
} from './place-recognition-reference';

const PATCH_COUNT = 65;
const EMBEDDING_WIDTH = 3;
const RESULT_CAPACITY = 2;
const DATABASE_GUARD_WORD = 0x4a17f00d;

// Float32 GeM, projection and normalization can each round independently.
// For the seeded two-patch, three-channel case, 32 unit roundoffs cover the
// reduction, scaling, power and cosine. The same bound in this harness is
// looser (about 336 roundoffs) to include the existing 65-patch PCA cases.
const ABSOLUTE_TOLERANCE = 2e-5;

function frames(
  first: readonly number[],
  last = first,
  secondPatchIndex = PATCH_COUNT - 1
): ReferencePatches {
  return {
    rows: Array.from({length: PATCH_COUNT}, (_, index) => {
      if (index === 0) return first;
      if (index === secondPatchIndex) return last;
      return first.map(() => NaN);
    }),
    validity: Array.from({length: PATCH_COUNT}, (_, index) => {
      if (index === 0) return 3;
      return Number(index === secondPatchIndex);
    }),
    complete: 1
  };
}

function unpackRows(values: Float32Array, width: number): number[][] {
  return Array.from({length: values.length / width}, (_, index) =>
    Array.from(values.subarray(index * width, (index + 1) * width))
  );
}

function frameIndexWords(index: bigint): [number, number] {
  return [Number(index % (1n << 32n)), Number(index / (1n << 32n))];
}

function harness(
  device: Device,
  capacity: number,
  {
    whitening,
    hasSourceCertificate = true,
    packIdsAndState = false,
    resultCapacity = RESULT_CAPACITY,
    embeddingWidth = whitening?.mean.length ?? EMBEDDING_WIDTH,
    patchCount = PATCH_COUNT
  }: {
    whitening?: ReferenceWhitening;
    hasSourceCertificate?: boolean;
    packIdsAndState?: boolean;
    resultCapacity?: number;
    embeddingWidth?: number;
    patchCount?: number;
  } = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function port<Format extends 'float32' | 'uint32' | 'uint32x2'>(
    id: string,
    format: Format,
    length: number,
    leadingWords = 0
  ) {
    const buffer = createOutputBuffer(
      device,
      leadingWords + length * (format === 'uint32x2' ? 2 : 1)
    );
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length, byteOffset: leadingWords * 4});
    return {view, buffer};
  }

  const descriptorWidth = whitening?.matrix.length ?? embeddingWidth;
  const patches = port('patches', 'float32', patchCount * embeddingWidth, 3);
  const patchValidity = port('patch-validity', 'uint32', patchCount);
  const patchComplete = hasSourceCertificate ? port('patch-complete', 'uint32', 1) : undefined;
  const frameStamp = port('frame-stamp', 'uint32', 4, 1);
  const parameters = port('parameters', 'uint32', GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT);
  const databaseDescriptors = port(
    'database-descriptors',
    'float32',
    capacity * descriptorWidth,
    1
  );
  const databaseIndices = port('database-indices', 'uint32x2', capacity);
  const stateWords = GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT;
  const packed = packIdsAndState
    ? port('packed-ids-and-state', 'uint32', 64 + stateWords)
    : undefined;
  const databaseState = packed
    ? {
        buffer: packed.buffer,
        view: graph.createDataView(packed.view.buffer, {
          format: 'uint32',
          length: stateWords,
          byteOffset: 256
        })
      }
    : port('database-state', 'uint32', stateWords);
  const descriptor = port('descriptor', 'float32', descriptorWidth);
  const validity = port('validity', 'uint32', 1);
  const ids = packed
    ? {
        buffer: packed.buffer,
        view: graph.createDataView(packed.view.buffer, {
          format: 'uint32x2',
          length: resultCapacity
        })
      }
    : port('ids', 'uint32x2', resultCapacity, 2);
  const idsPrefix = packed ? [] : [123, 456];
  const similarity = port('similarity', 'float32', resultCapacity);
  const count = port('count', 'uint32', 1);
  const requiredCount = port('required-count', 'uint32', 1);
  const overflow = port('overflow', 'uint32', 1);
  const complete = port('complete', 'uint32', 1);

  const whiteningPorts = whitening && {
    dimensions: descriptorWidth,
    matrix: port('matrix', 'float32', descriptorWidth * embeddingWidth),
    mean: port('mean', 'float32', embeddingWidth)
  };
  let uploadedWhitening: ReferenceWhitening | undefined;
  if (whitening && whiteningPorts) {
    const coefficients = Float32Array.from(whitening.matrix.flat());
    const mean = Float32Array.from(whitening.mean);
    whiteningPorts.matrix.buffer.write(coefficients);
    whiteningPorts.mean.buffer.write(mean);
    uploadedWhitening = {matrix: unpackRows(coefficients, embeddingWidth), mean: Array.from(mean)};
  }
  const descriptorWords = new Uint32Array(capacity * descriptorWidth + 1).fill(0x7fc00000);
  descriptorWords[0] = DATABASE_GUARD_WORD;
  databaseDescriptors.buffer.write(descriptorWords);
  databaseIndices.buffer.write(new Uint32Array(capacity * 2).fill(1));
  if (idsPrefix.length) ids.buffer.write(Uint32Array.from(idsPrefix));

  const contributor = new GPUPlaceRecognition({
    patchCount,
    embeddingWidth,
    patches: {
      patchEmbeddings: patches.view,
      patchValidity: patchValidity.view,
      ...(patchComplete && {status: {complete: patchComplete.view}})
    },
    frameStamp: frameStamp.view,
    parameters: parameters.view,
    whitening: whiteningPorts && {
      dimensions: whiteningPorts.dimensions,
      matrix: whiteningPorts.matrix.view,
      mean: whiteningPorts.mean.view
    },
    database: {
      capacity,
      descriptors: databaseDescriptors.view,
      frameIndices: databaseIndices.view,
      state: databaseState.view
    },
    output: {
      descriptor: descriptor.view,
      validity: validity.view,
      ids: ids.view,
      similarity: similarity.view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        complete: complete.view
      }
    }
  });
  const reference = new PlaceRecognitionReference(capacity, resultCapacity, uploadedWhitening);
  let compiled: ReturnType<typeof graph.compile>;
  try {
    graph.add(contributor);
    compiled = graph.compile();
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }

  function expectVector(actual: number[], expected: number[], label: string) {
    expect(actual, label).toHaveLength(expected.length);
    for (const [index, value] of expected.entries()) {
      if (value === -Infinity) {
        expect(actual[index], label).toBe(value);
      } else {
        expect(Number.isFinite(actual[index]), label).toBe(true);
        expect(Math.abs(actual[index] - value), label).toBeLessThanOrEqual(ABSOLUTE_TOLERANCE);
      }
    }
  }

  return {
    async verify(input: ReferencePatches, frame: ReferenceFrame, encodedParameters?: Uint32Array) {
      frameStamp.buffer.write(
        packGPUFrameStamp({
          frameIndex: frame.frameIndex,
          timestampMicroseconds: frame.timestampMicroseconds ?? 0
        }),
        frameStamp.view.byteOffset
      );
      parameters.buffer.write(encodedParameters ?? getGPUPlaceRecognitionParameterValues(frame));
      const patchValues = Float32Array.from(input.rows.flat());
      const mask = Uint32Array.from(input.validity ?? new Array(patchCount).fill(1));
      const certificate = Uint32Array.of(input.complete ?? 0);
      patches.buffer.write(patchValues, patches.view.byteOffset);
      patchValidity.buffer.write(mask);
      patchComplete?.buffer.write(certificate);
      const expected = reference.submit(
        {
          rows: unpackRows(patchValues, embeddingWidth),
          validity: Array.from(mask),
          complete: patchComplete ? certificate[0] : undefined
        },
        frame
      );
      submitGraph(device, compiled);
      const label = `frame ${frame.frameIndex}, insert ${frame.insertKeyframe ?? true}`;
      const [
        actualIds,
        actualScores,
        actualDescriptor,
        actualValidity,
        counts,
        required,
        overflowed,
        certified
      ] = await Promise.all([
        readUint32(ids.buffer, idsPrefix.length + resultCapacity * 2),
        readFloat32(similarity.buffer),
        readFloat32(descriptor.buffer),
        readUint32(validity.buffer),
        readUint32(count.buffer),
        readUint32(requiredCount.buffer),
        readUint32(overflow.buffer),
        readUint32(complete.buffer)
      ]);
      const expectedIndexWords = Array.from({length: resultCapacity}, (_, index) =>
        frameIndexWords(expected.ids[index] ?? 0n)
      ).flat();
      expect(actualIds, label).toEqual([...idsPrefix, ...expectedIndexWords]);
      expect(counts, label).toEqual([expected.count]);
      expect(required, label).toEqual([expected.requiredCount]);
      expect(overflowed, label).toEqual([expected.overflow]);
      expect(certified, label).toEqual([expected.complete]);
      expect(actualValidity, label).toEqual([Number(Boolean(expected.descriptor))]);
      expectVector(actualScores, expected.similarity, label);
      if (expected.descriptor) {
        expectVector(actualDescriptor, expected.descriptor, label);
      } else {
        expect(actualDescriptor.every(Number.isNaN), label).toBe(true);
      }
      return {
        ids: Array.from({length: counts[0]}, (_, index) => {
          const word = idsPrefix.length + index * 2;
          return (BigInt(actualIds[word + 1]) << 32n) | BigInt(actualIds[word]);
        }),
        descriptor: actualDescriptor,
        similarity: actualScores,
        count: counts[0],
        requiredCount: required[0],
        overflow: overflowed[0],
        complete: certified[0],
        validity: actualValidity[0]
      };
    },
    async readDatabase() {
      const stateWordOffset = databaseState.view.byteOffset / 4;
      const [state, indices, descriptorWords] = await Promise.all([
        readUint32(databaseState.buffer, stateWordOffset + stateWords),
        readUint32(databaseIndices.buffer),
        readUint32(databaseDescriptors.buffer)
      ]);
      expect(descriptorWords[0]).toBe(DATABASE_GUARD_WORD);
      return {state: state.slice(stateWordOffset), indices, descriptorWords};
    },
    seedFullDatabase(firstFrameIndex: number, rows: number[][], power: number) {
      expect(rows).toHaveLength(capacity);
      const values = Float32Array.from(rows.flat());
      const indices = rows.map((_, index) => BigInt(firstFrameIndex) + BigInt(index));
      const lastFrameIndex = indices[capacity - 1];
      const parameterWords = getGPUPlaceRecognitionParameterValues({power});
      databaseDescriptors.buffer.write(values, databaseDescriptors.view.byteOffset);
      databaseIndices.buffer.write(Uint32Array.from(indices.flatMap(frameIndexWords)));
      databaseState.buffer.write(
        Uint32Array.of(capacity, 0, ...frameIndexWords(lastFrameIndex), parameterWords[2]),
        databaseState.view.byteOffset
      );
      reference.seed(
        unpackRows(values, descriptorWidth).map((descriptor, index) => ({
          frameIndex: indices[index],
          descriptor
        })),
        power
      );
    },
    writeWhiteningMatrix(matrix: number[][]) {
      if (!whiteningPorts || !uploadedWhitening) throw new Error('expected whitening ports');
      const values = Float32Array.from(matrix.flat());
      whiteningPorts.matrix.buffer.write(values);
      uploadedWhitening.matrix = unpackRows(values, embeddingWidth);
    },
    reset() {
      databaseState.buffer.write(new Uint32Array(stateWords), databaseState.view.byteOffset);
      reference.reset();
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('matches the CPU oracle on FIFO replay, temporal boundaries, ties, and incomplete submissions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = harness(device, 3, {packIdsAndState: true});
  const horizontal = frames([1, 0, 0]);
  const vertical = frames([0, 1, 0]);
  try {
    await test.verify(horizontal, {frameIndex: 7});
    await test.verify(vertical, {frameIndex: 11, recentFrameWindow: 4});
    await test.verify(horizontal, {frameIndex: 13});
    await test.verify(horizontal, {frameIndex: 16, recentFrameWindow: 3, insertKeyframe: false});
    expect((await test.verify(horizontal, {frameIndex: 16})).ids).toEqual([7n, 13n]);
    const databaseBeforeRejections = await test.readDatabase();
    expect(databaseBeforeRejections).toMatchObject({
      state: [3, 1, 16, 0, 0x40400000],
      indices: [16, 0, 11, 0, 13, 0]
    });
    expect((await test.verify(horizontal, {frameIndex: 17, insertKeyframe: false})).ids).toEqual([
      13n,
      16n
    ]);
    await test.verify(horizontal, {frameIndex: 13, insertKeyframe: false});
    await test.verify(horizontal, {frameIndex: 16});
    await test.verify({...vertical, complete: 0}, {frameIndex: 18});
    await test.verify(frames([0, -1, 0]), {frameIndex: 19});
    await test.verify(frames([1, -1, NaN]), {frameIndex: 20});
    await test.verify({...horizontal, validity: new Array(PATCH_COUNT).fill(0)}, {frameIndex: 21});
    await test.verify(horizontal, {frameIndex: 22, power: 1});
    await test.verify(horizontal, {frameIndex: 23, power: NaN}, Uint32Array.of(0, 1, 0x7fc00000));
    await test.verify(horizontal, {
      frameIndex: 24,
      recentFrameWindow: 0xffffffff,
      insertKeyframe: false
    });
    expect(await test.readDatabase()).toEqual(databaseBeforeRejections);
    test.reset();
    const mixed = frames([0, 2, 0], [4, 2, 0]);
    const arithmetic = await test.verify(mixed, {frameIndex: 0, power: 1});
    test.reset();
    const quadratic = await test.verify(mixed, {frameIndex: 0, power: 2});
    expect(arithmetic.descriptor[0]).toBeCloseTo(1 / Math.sqrt(2), 5);
    expect(quadratic.descriptor[0]).toBeCloseTo(Math.sqrt(2 / 3), 5);
    test.reset();
    await test.verify(frames([0, 2e20, 0], [4e20, 2e20, 0]), {frameIndex: 0, power: 16});
    const scaled = await test.verify(frames([0, 2e-30, 0], [4e-30, 2e-30, 0]), {
      frameIndex: 0xfffffffe,
      recentFrameWindow: 0xfffffffd,
      insertKeyframe: false,
      power: 16
    });
    expect(scaled.ids).toEqual([0n]);
    expect(scaled.similarity[0]).toBeCloseTo(1, 5);
  } finally {
    test.destroy();
  }
});

it('matches centered rectangular PCA whitening and preserves negative cosine similarities', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = harness(device, 3, {
    whitening: {
      matrix: [
        [0, 2, 0],
        [-1, 0, 3]
      ],
      mean: [0.1, 0.3, 0]
    }
  });
  try {
    await test.verify(frames([1, 0, 0]), {frameIndex: 0, power: 2});
    await test.verify(frames([0, 1, 0]), {frameIndex: 2, power: 2});
    const result = await test.verify(frames([3, -7, 0], [0, 4, 0]), {
      frameIndex: 3,
      power: 2,
      insertKeyframe: false
    });
    expect(result.descriptor[0]).toBeCloseTo(2 / Math.sqrt(5), 5);
    expect(result.descriptor[1]).toBeCloseTo(-1 / Math.sqrt(5), 5);
    expect(result.ids).toEqual([2n, 0n]);
    expect(result.similarity[1]).toBeLessThan(0);
    await test.verify({...frames([1, 0, 0]), complete: 0}, {frameIndex: 4, power: 2});
  } finally {
    test.destroy();
  }
});

it('keeps source certification separate from descriptor validity and insertion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = frames([1, 0, 0]);
  const withCertificate = harness(device, 2);
  try {
    const empty = await withCertificate.readDatabase();
    for (const complete of [0, 2]) {
      expect(await withCertificate.verify({...input, complete}, {frameIndex: 5})).toMatchObject({
        descriptor: [1, 0, 0],
        validity: 1,
        complete: 0,
        count: 0
      });
      expect(await withCertificate.readDatabase()).toEqual(empty);
    }
    expect(await withCertificate.verify(input, {frameIndex: 5})).toMatchObject({
      validity: 1,
      complete: 1,
      count: 0
    });
    const certified = await withCertificate.readDatabase();
    expect(certified.state).toEqual([1, 1, 5, 0, 0x40400000]);
    expect(await withCertificate.verify({...input, complete: 2}, {frameIndex: 6})).toMatchObject({
      ids: [5n],
      validity: 1,
      complete: 0,
      count: 1
    });
    expect(await withCertificate.readDatabase()).toEqual(certified);
  } finally {
    withCertificate.destroy();
  }

  const withoutCertificate = harness(device, 1, {hasSourceCertificate: false});
  try {
    const empty = await withoutCertificate.readDatabase();
    expect(await withoutCertificate.verify(input, {frameIndex: 5})).toMatchObject({
      descriptor: [1, 0, 0],
      validity: 1,
      complete: 0,
      count: 0
    });
    expect(await withoutCertificate.readDatabase()).toEqual(empty);
    withoutCertificate.seedFullDatabase(5, [[1, 0, 0]], 3);
    const seeded = await withoutCertificate.readDatabase();
    expect(await withoutCertificate.verify(input, {frameIndex: 6})).toMatchObject({
      ids: [5n],
      validity: 1,
      complete: 0,
      count: 1
    });
    expect(await withoutCertificate.readDatabase()).toEqual(seeded);
  } finally {
    withoutCertificate.destroy();
  }
});

it('pools an admitted signal and propagates an admitted NaN from lane 63', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = harness(device, 2);
  try {
    const pooled = await test.verify(frames([3, 0, 0], [0, 4, 0], 63), {
      frameIndex: 0,
      power: 2
    });
    expect(pooled.descriptor[0]).toBeCloseTo(0.6, 5);
    expect(pooled.descriptor[1]).toBeCloseTo(0.8, 5);
    expect(pooled.descriptor[2]).toBe(0);
    const before = await test.readDatabase();
    const invalid = await test.verify(frames([3, 0, 0], [0, NaN, 0], 63), {
      frameIndex: 1,
      power: 2
    });
    expect(invalid).toMatchObject({validity: 0, complete: 0, count: 0});
    expect(await test.readDatabase()).toEqual(before);
  } finally {
    test.destroy();
  }
});

it('combines live candidates from both exact-search tiles', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = harness(device, 129);
  try {
    const rows = Array.from({length: 129}, (_, slot) => {
      if (slot === 127) return [0.6, 0.8, 0];
      if (slot === 128) return [1, 0, 0];
      return [0, 1, 0];
    });
    test.seedFullDatabase(100, rows, 3);
    const result = await test.verify(frames([1, 0, 0]), {frameIndex: 229, insertKeyframe: false});
    expect(result).toMatchObject({ids: [228n, 227n], count: 2, requiredCount: 129, overflow: 1});
    expect(result.similarity[0]).toBeCloseTo(1, 5);
    expect(result.similarity[1]).toBeCloseTo(0.6, 5);
  } finally {
    test.destroy();
  }
});

it('compares the rounded PCA inputs and exercises the documented projection bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cancellation = harness(device, 1, {
    whitening: {matrix: [[1, 0, 0]], mean: [1 - 2 ** -26, 0, 0]}
  });
  try {
    const result = await cancellation.verify(frames([1, 0, 0]), {frameIndex: 0});
    expect(result).toMatchObject({validity: 0, complete: 0});
    expect(result.descriptor.every(Number.isNaN)).toBe(true);
  } finally {
    cancellation.destroy();
  }

  const coefficient = 2 ** 125;
  const bounded = harness(device, 1, {
    whitening: {matrix: [[coefficient, coefficient, coefficient, coefficient]], mean: [0, 0, 0, 0]}
  });
  try {
    // The exact centered vector is [0.5, 0.5, 0.5, 0.5], for a row sum of 2^126.
    expect(await bounded.verify(frames([1, 1, 1, 1]), {frameIndex: 0})).toMatchObject({
      descriptor: [1],
      validity: 1,
      complete: 1
    });
  } finally {
    bounded.destroy();
  }
});

it('keeps full frame identities, age and chronological ties across uint32 rollover', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = harness(device, 3, {packIdsAndState: true});
  const beforeRollover = 0xffffffffn;
  const rollover = 1n << 32n;
  const axis = frames([1, 0, 0]);
  const perpendicular = frames([0, 1, 0]);
  try {
    expect(await test.verify(axis, {frameIndex: 0})).toMatchObject({count: 0, complete: 1});
    expect(await test.verify(perpendicular, {frameIndex: beforeRollover})).toMatchObject({
      ids: [0n],
      count: 1,
      complete: 1
    });
    // Zero is older by 2^32. The just-previous frame is younger by one across the borrow.
    expect(
      await test.verify(axis, {
        frameIndex: rollover,
        recentFrameWindow: 0xffffffff,
        timestampMicroseconds: -7n
      })
    ).toMatchObject({ids: [0n], count: 1, complete: 1});
    expect(
      await test.verify(axis, {
        frameIndex: rollover,
        recentFrameWindow: 1,
        insertKeyframe: false
      })
    ).toMatchObject({ids: [0n], count: 1, complete: 1});
    expect(
      await test.verify(axis, {
        frameIndex: rollover + 1n,
        recentFrameWindow: 1,
        insertKeyframe: false
      })
    ).toMatchObject({ids: [0n, beforeRollover], count: 2, complete: 1});

    // Both matching IDs have a zero low word. The older one is still visible before eviction.
    expect(await test.verify(axis, {frameIndex: rollover + 1n})).toMatchObject({
      ids: [0n, rollover],
      requiredCount: 3,
      overflow: 1,
      complete: 1
    });
    expect(await test.readDatabase()).toMatchObject({
      indices: [1, 1, 0xffffffff, 0, 0, 1],
      state: [3, 1, 1, 1, 0x40400000]
    });
    // A diagonal query ties all three survivors. Slot zero now contains the youngest frame.
    expect(
      await test.verify(frames([1, 1, 0]), {
        frameIndex: rollover + 2n,
        insertKeyframe: false
      })
    ).toMatchObject({ids: [beforeRollover, rollover], requiredCount: 3, complete: 1});
    expect(await test.verify(axis, {frameIndex: 2})).toMatchObject({count: 0, complete: 0});

    test.reset();
    const maximum = (1n << 64n) - 1n;
    await test.verify(axis, {frameIndex: maximum - 1n});
    expect(await test.verify(axis, {frameIndex: maximum})).toMatchObject({
      ids: [maximum - 1n],
      count: 1,
      complete: 1
    });
    expect((await test.readDatabase()).state).toEqual([2, 2, 0xffffffff, 0xffffffff, 0x40400000]);
  } finally {
    test.destroy();
  }
});

it('retains the sign of a nonzero whitening residual and inserts it across cancellation orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const projections = [
    [0.5, 0.5 + 2 ** -24, -0.5, -0.5],
    [0.5, -0.5, 0.5 + 2 ** -24, -0.5],
    [2 ** 26, 2, -(2 ** 26), -1],
    [2 ** 65, 2, -(2 ** 65), 0]
  ];
  const test = harness(device, 1, {
    whitening: {matrix: [projections[0]], mean: [0, 0, 0, 0]}
  });
  try {
    for (const projection of projections) {
      test.reset();
      test.writeWhiteningMatrix([projection]);
      // A uniform patch normalizes to [1/2, 1/2, 1/2, 1/2].
      // The four exact projections are 2^-25, 2^-25, 1/2 and 1.
      const onePatch = frames([1, 1, 1, 1], undefined, 0);
      const result = await test.verify(onePatch, {frameIndex: 1, power: 1});
      expect(result.descriptor).toEqual([1]);
      expect(result.validity).toBe(1);
      const database = await test.readDatabase();
      expect(database.state[0]).toBe(1);
      expect(database.indices).toEqual([1, 0]);
      expect(database.descriptorWords).toEqual([DATABASE_GUARD_WORD, 0x3f800000]);
    }
  } finally {
    test.destroy();
  }
});

it('ranks an identical keyframe ahead of a near match and bounds the published cosine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = harness(device, 2, {resultCapacity: 1, embeddingWidth: 2});
  try {
    const exact = frames([1, 4], undefined, 0);
    const near = frames([1, 4 + 2 ** -14], undefined, 0);
    await test.verify(exact, {frameIndex: 1, power: 1});
    await test.verify(near, {frameIndex: 2, power: 1});
    // The two rays have determinant 2^-14, so the second cosine is strictly below one.
    // Chronological order also gives the same winner if the scores round to a tie.
    const result = await test.verify(exact, {
      frameIndex: 3,
      power: 1,
      insertKeyframe: false
    });
    expect(result.ids).toEqual([1n]);
    for (const score of result.similarity.slice(0, result.count)) {
      expect(score).toBeGreaterThanOrEqual(-1);
      expect(score).toBeLessThanOrEqual(1);
      // A two-component dot, the two norms and their division need at most sixteen
      // unit roundoffs for this unit-normalized exact match.
      expect(1 - score).toBeLessThanOrEqual(16 * 2 ** -24);
    }
    expect([result.count, result.requiredCount, result.overflow, result.complete]).toEqual([
      1, 2, 1, 1
    ]);
  } finally {
    test.destroy();
  }
});

it('matches the float64 GeM and sorted retrieval over seeded keyframes, gaps and reset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = harness(device, 3);
  const random = createSeededRandom(0xeef263);
  const samples = Array.from({length: 24}, () =>
    frames([2 * random(), random(), 0.1 + random()], [0.1 + random(), 1 + random(), random()])
  );
  try {
    for (const [index, input] of samples.entries()) {
      // Every step skips a frame. A three-slot ring repeatedly overflows while
      // two output slots retain the correct highest scores and report required count.
      const state = {frameIndex: 2 * index + 1, power: 2};
      await test.verify(input, state);
    }
    const query = {frameIndex: 51, power: 2, insertKeyframe: false};
    const expectedReplay = await test.verify(samples[7], query);
    expect(await test.verify(samples[7], query)).toEqual(expectedReplay);
    test.reset();
    expect(await test.verify(samples[7], query)).toMatchObject({
      count: 0,
      requiredCount: 0,
      complete: 1
    });
  } finally {
    test.destroy();
  }
});

it('pools the last patch at maximum capacity and clears an all-masked frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const patchCount = 4096;
  const test = harness(device, 1, {patchCount, embeddingWidth: 1, resultCapacity: 1});
  try {
    const rows = Array.from({length: patchCount}, (_, index) => [
      index + 1 === patchCount ? 4 : NaN
    ]);
    const validity = Array.from({length: patchCount}, (_, index) =>
      Number(index + 1 === patchCount)
    );
    const accepted = await test.verify({rows, validity, complete: 1}, {frameIndex: 1, power: 1});
    expect(accepted).toMatchObject({descriptor: [1], validity: 1, complete: 1, count: 0});
    validity[patchCount - 1] = 0;
    const rejected = await test.verify({rows, validity, complete: 1}, {frameIndex: 2, power: 1});
    expect(rejected).toMatchObject({descriptor: [NaN], validity: 0, complete: 0, count: 0});
    expect((await test.readDatabase()).indices).toEqual([1, 0]);
  } finally {
    test.destroy();
  }
});
