// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUGeometryQuantization,
  getGPUGeometryQuantizationParameterValues,
  type GPUGeometryQuantizationProps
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
  ADJACENT_PARCELS,
  CANCELLATION_TRIANGLE,
  DISJOINT_SNAP_CONTACT,
  ESCAPING_HOLE,
  NARROW_NECK,
  POINT_TOUCHING_TRIANGLES,
  SHIFTED_PARCELS,
  SHIFTED_PARCELS_AND_SQUARE,
  SHIFTED_SQUARE,
  SHORTCUT_OVER_HOLE,
  WINDING_FLIP,
  inspectRingEdges,
  inspectSharedSourceChains,
  locateInRing,
  readCoverageRings,
  signedRingArea
} from './geometry-coverage-oracle';
import {
  CODEC_EXTENT,
  CODEC_FEATURES,
  computeGeometryQuantizationOracle,
  flattenFeatures,
  readCodecGridPositions
} from './geometry-quantization-oracle';
import {createCodecOutput, type CreateCodecView} from './geometry-quantization-test-utils';

const PARCEL_EXTENT = [0, 0, 15, 15] as const;
const NECK_EXTENT = [0, 0, 15.9375, 15.9375] as const;
const FLOAT_TOLERANCE = 1e-5;

async function withCodec(
  device: Device,
  features: Parameters<typeof flattenFeatures>[0],
  extent: readonly [number, number, number, number],
  bits: readonly number[],
  tolerances: readonly number[],
  simplification: GPUGeometryQuantizationProps['simplification'],
  check: (fixture: {
    submit: (nextTolerances?: readonly number[]) => void;
    readStatus: () => Promise<{
      complete: number;
      validity: number[];
      invalidCount: number;
      iterationCount: number;
      iterationLimitReached: number;
      converged: number;
    }>;
    readLevel: (index: number) => Promise<{
      byteCounts: number[];
      partOffsets: number[];
      wordOffsets: number[];
      words: number[];
      positions: number[];
      errors: number[];
    }>;
    partKinds: Buffer;
    readSavedPositions: (length: number) => Promise<number[]>;
  }) => Promise<void>,
  decodeSavedLevel = false
): Promise<void> {
  const scene = flattenFeatures(features);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs = new Map<string, Buffer>();
  const vertexCount = scene.positions.length / 2;
  const partCount = scene.partKinds.length;
  const featureCount = scene.featureOffsets.length - 1;
  const makeInput = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const makeOutput: CreateCodecView = (name, format, length) => {
    const width = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const buffer = createOutputBuffer(device, length * width);
    buffers.push(buffer);
    outputs.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  const words = (name: string, length?: number) => readUint32(outputs.get(name)!, length);
  const floats = (name: string, length?: number) => readFloat32(outputs.get(name)!, length);
  const pack = (levelTolerances: readonly number[]) =>
    getGPUGeometryQuantizationParameterValues({extent, tolerances: levelTolerances});
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: 4 + bits.length,
    values: pack(tolerances)
  });
  try {
    const partKinds = makeInput(scene.partKinds);
    const inputFeatureOffsets = importGraphBuffer(
      graph,
      'input-features',
      makeInput(scene.featureOffsets),
      'uint32',
      featureCount + 1
    );
    const parameterView = parameters.importToGraph(graph);
    const output = createCodecOutput(makeOutput, vertexCount, partCount, featureCount, bits);
    graph.add(
      new GPUGeometryQuantization({
        simplification,
        positions: importGraphBuffer(
          graph,
          'input-positions',
          makeInput(scene.positions),
          'float32x2',
          vertexCount
        ),
        featureOffsets: inputFeatureOffsets,
        partOffsets: importGraphBuffer(
          graph,
          'input-parts',
          makeInput(scene.partOffsets),
          'uint32',
          partCount + 1
        ),
        partKinds: importGraphBuffer(graph, 'input-kinds', partKinds, 'uint32', partCount),
        parameters: parameterView,
        output
      })
    );
    if (decodeSavedLevel) {
      const level = output.levels[0];
      graph.add(
        new GPUGeometryQuantization({
          id: 'public-saved-stream-decoder',
          mode: 'decode',
          bits: level.bits,
          featureOffsets: inputFeatureOffsets,
          partOffsets: level.partOffsets,
          wordOffsets: level.wordOffsets,
          byteCounts: level.byteCounts,
          words: level.words,
          parameters: parameterView,
          output: {
            positions: makeOutput('savedPositions', 'float32x2', vertexCount),
            validity: makeOutput('savedValidity', 'uint32', featureCount),
            sourceFeatureRows: makeOutput('savedSourceFeatureRows', 'uint32', featureCount),
            status: {
              complete: makeOutput('savedComplete', 'uint32', 1),
              invalidCount: makeOutput('savedInvalidCount', 'uint32', 1)
            }
          }
        })
      );
    }
    const compiled = graph.compile();
    try {
      await check({
        partKinds,
        async readSavedPositions(length) {
          expect(await words('savedComplete')).toEqual([1]);
          expect(await words('savedValidity')).toEqual(Array(featureCount).fill(1));
          return floats('savedPositions', length);
        },
        submit(nextTolerances) {
          if (nextTolerances) parameters.write(pack(nextTolerances));
          submitGraph(device, compiled, undefined);
        },
        async readStatus() {
          const [complete] = await words('complete');
          const [invalidCount] = await words('invalidCount');
          const [iterationCount] = await words('iterationCount');
          const [iterationLimitReached] = await words('iterationLimitReached');
          const [converged] = await words('converged');
          return {
            complete,
            invalidCount,
            iterationCount,
            iterationLimitReached,
            converged,
            validity: await words('validity')
          };
        },
        async readLevel(index) {
          const wordOffsets = await words(`wordOffsets-${index}`);
          const partOffsets = await words(`partOffsets-${index}`);
          const wordCount = wordOffsets[featureCount];
          const positionCount = partOffsets[partCount];
          return {
            wordOffsets,
            partOffsets,
            byteCounts: await words(`byteCounts-${index}`),
            words: wordCount ? await words(`words-${index}`, wordCount) : [],
            positions: positionCount ? await floats(`positions-${index}`, 2 * positionCount) : [],
            errors: await floats(`errors-${index}`)
          };
        }
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

it('simplifies one shared seam, retains the hole and rewrites status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    ADJACENT_PARCELS,
    PARCEL_EXTENT,
    [4],
    [1.25],
    'coverage',
    async fixture => {
      fixture.submit();
      expect(await fixture.readStatus()).toEqual({
        complete: 1,
        invalidCount: 0,
        iterationCount: 1,
        iterationLimitReached: 0,
        converged: 1,
        validity: [1, 1]
      });
      const level = await fixture.readLevel(0);
      expect(level.partOffsets).toEqual([0, 5, 10, 15]);
      expect(await fixture.readSavedPositions(level.positions.length)).toEqual(level.positions);
      const [left, hole, right] = readCoverageRings(level.positions, level.partOffsets);
      expect(inspectRingEdges([left, hole, right])).toEqual({invalidContacts: 0, sharedEdges: 1});
      expect(
        inspectSharedSourceChains(
          [left, hole, right],
          ADJACENT_PARCELS.flatMap(feature => feature.map(part => part.vertices))
        )
      ).toEqual({shared: 1, introduced: 0});
      expect(left.slice(1, 3)).toEqual([
        [4, 0],
        [4, 4]
      ]);
      expect(right.slice(2, 4)).toEqual([
        [4, 4],
        [4, 0]
      ]);
      expect([signedRingArea(left), signedRingArea(hole), signedRingArea(right)]).toEqual([
        16, -4, 16
      ]);
      expect(locateInRing(hole[0], left)).toBe('inside');
      expect(locateInRing([2, 2], hole)).toBe('inside');
      expect(locateInRing([2, 2], right)).toBe('outside');
      for (const feature of [0, 1]) {
        const taggedWords = level.words.slice(
          level.wordOffsets[feature],
          level.wordOffsets[feature + 1]
        );
        // An overlong zero and version byte precede the first coordinate varint.
        expect(taggedWords[0] & 0xffffff).toBe(0x020080);
        const varints = taggedWords.map(
          (word, row) => ((word >>> 24) | ((taggedWords[row + 1] ?? 0) << 8)) >>> 0
        );
        const sourceGrid = readCodecGridPositions(varints, level.byteCounts[feature] - 3);
        expect(sourceGrid).toEqual(feature === 0 ? [...left, ...hole] : right);
        const distance = level.errors[4 * feature];
        expect(Number.isFinite(distance)).toBe(true);
        expect(Math.abs(distance - 1)).toBeLessThan(FLOAT_TOLERANCE);
      }

      fixture.submit([0]);
      expect(await fixture.readStatus()).toEqual({
        complete: 1,
        invalidCount: 0,
        iterationCount: 1,
        iterationLimitReached: 0,
        converged: 1,
        validity: [1, 1]
      });
      expect((await fixture.readLevel(0)).partOffsets).toEqual([0, 6, 11, 17]);

      // A line in the first feature violates the per-frame polygon layout. Neither parcel may
      // retain a certified payload from the previous submission.
      fixture.partKinds.write(Uint32Array.of(1, 3, 2));
      fixture.submit();
      expect(await fixture.readStatus()).toEqual({
        complete: 0,
        invalidCount: 1,
        iterationCount: 0,
        iterationLimitReached: 0,
        converged: 0,
        validity: [0, 0]
      });
      const malformed = await fixture.readLevel(0);
      expect(malformed.partOffsets).toEqual([0, 0, 0, 0]);
      expect(malformed.byteCounts).toEqual([0, 0]);
      expect(malformed.errors.every(Number.isNaN)).toBe(true);
    },
    true
  );
});

it('retries the full seam when a valid shortcut exceeds the combined snap and simplify tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    SHIFTED_PARCELS,
    PARCEL_EXTENT,
    [4],
    [1.125],
    'coverage',
    async fixture => {
      fixture.submit();
      // The short seam is 1.375 from the original bulge. Keeping the bulge limits the
      // error to 0.375 because every retained point moves at most that far.
      expect(await fixture.readStatus()).toEqual({
        complete: 1,
        invalidCount: 0,
        iterationCount: 1,
        iterationLimitReached: 0,
        converged: 1,
        validity: [1, 1]
      });
      const level = await fixture.readLevel(0);
      expect(level.partOffsets).toEqual([0, 6, 11, 17]);
      const rings = readCoverageRings(level.positions, level.partOffsets);
      expect(inspectRingEdges(rings)).toEqual({invalidContacts: 0, sharedEdges: 2});
      expect(rings[0].slice(1, 4)).toEqual([
        [4, 0],
        [5, 2],
        [4, 4]
      ]);
      expect(rings[2].slice(2, 5)).toEqual([
        [4, 4],
        [5, 2],
        [4, 0]
      ]);
      for (const distance of [level.errors[0], level.errors[4]]) {
        expect(Number.isFinite(distance)).toBe(true);
        expect(Math.abs(distance - 0.375)).toBeLessThan(FLOAT_TOLERANCE);
      }
    }
  );
});

it('publishes the fine neck but withholds the coarse level where opposite banks merge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    NARROW_NECK,
    NECK_EXTENT,
    [8, 4],
    [0.05, 0],
    'coverage',
    async fixture => {
      fixture.submit();
      expect(await fixture.readStatus()).toMatchObject({
        complete: 0,
        invalidCount: 0,
        iterationCount: 2,
        validity: [0]
      });
      const fine = await fixture.readLevel(0);
      const [neck] = readCoverageRings(fine.positions, fine.partOffsets);
      expect(inspectRingEdges([neck]).invalidContacts).toBe(0);
      expect(signedRingArea(neck)).toBeCloseTo(32.5, 4);
      expect(locateInRing([5, 2.125], neck)).toBe('inside');
      expect(locateInRing([5, 1.875], neck)).toBe('outside');
      expect(Number.isFinite(fine.errors[0])).toBe(true);
      expect(fine.errors[0]).toBeLessThan(FLOAT_TOLERANCE);

      const coarse = await fixture.readLevel(1);
      expect(coarse.partOffsets).toEqual([0, 0]);
      expect(coarse.wordOffsets).toEqual([0, 0]);
      expect(coarse.byteCounts).toEqual([0]);
      expect(coarse.errors.every(Number.isNaN)).toBe(true);
    }
  );
});

it('leaves topology-safe geometry available when snapping alone exceeds tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(device, SHIFTED_SQUARE, PARCEL_EXTENT, [4], [0], 'coverage', async fixture => {
    fixture.submit();
    expect(await fixture.readStatus()).toEqual({
      complete: 0,
      invalidCount: 0,
      iterationCount: 1,
      iterationLimitReached: 0,
      converged: 1,
      validity: [1]
    });
    const level = await fixture.readLevel(0);
    expect(level.partOffsets).toEqual([0, 5]);
    const [square] = readCoverageRings(level.positions, level.partOffsets);
    expect(signedRingArea(square)).toBe(16);
    expect(inspectRingEdges([square]).invalidContacts).toBe(0);
    // Opposite corners in the translated boundaries are at distance sqrt(2)/8.
    expect(Number.isFinite(level.errors[0])).toBe(true);
    expect(Math.abs(level.errors[0] - Math.SQRT2 / 8)).toBeLessThan(FLOAT_TOLERANCE);
  });
});

it('preserves legacy per-feature payload words with no coverage option', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    CODEC_FEATURES,
    CODEC_EXTENT,
    [8, 2],
    [0, 40],
    undefined,
    async fixture => {
      fixture.submit();
      for (const [index, bits, tolerance] of [
        [0, 8, 0],
        [1, 2, 40]
      ]) {
        const gpu = await fixture.readLevel(index);
        const reference = computeGeometryQuantizationOracle(
          CODEC_FEATURES,
          CODEC_EXTENT,
          bits,
          tolerance
        );
        expect(gpu.words).toEqual(reference.words);
        expect(gpu.wordOffsets).toEqual(reference.wordOffsets);
        expect(gpu.byteCounts).toEqual(reference.byteCounts);
        expect(gpu.partOffsets).toEqual(reference.partOffsets);
      }
    }
  );
});

it('pins the legacy reconstruction word and boundary error for a saved lattice point', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extent = [-1, 0, 1, 3] as const;
  const features = [[{kind: 'point', vertices: [[Math.fround(1 / 3), 0]]}]] as const;
  await withCodec(
    device,
    features,
    extent,
    [2],
    [0],
    undefined,
    async fixture => {
      fixture.submit();
      const level = await fixture.readLevel(0);
      expect(level.words).toEqual([0x00000004]);
      expect(level.byteCounts).toEqual([2]);
      // Legacy rounds 2/3 to f32, doubles it and subtracts 1. The source was exactly one
      // binary32 step below that result, so the continuous point boundary error is one ULP.
      expect(Array.from(new Uint32Array(Float32Array.from(level.positions).buffer))).toEqual([
        0x3eaaaaac, 0
      ]);
      expect(level.errors).toEqual([2 ** -25, 0, 0, 0]);
      expect(await fixture.readSavedPositions(2)).toEqual(level.positions);
    },
    true
  );
});

it('reads saved payload versions independently and rejects an unknown tag', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'saved-coordinate-versions'});
  const buffers: Buffer[] = [];
  const input = (name: string, values: readonly number[]) => {
    const buffer = createInputBuffer(device, Uint32Array.from(values));
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, 'uint32', values.length);
  };
  const destination = (words: number) => {
    const buffer = createOutputBuffer(device, words);
    buffers.push(buffer);
    return buffer;
  };
  try {
    const extent = createInputBuffer(device, Float32Array.of(-1, 0, 1, 3));
    buffers.push(extent);
    const positions = destination(6);
    const validity = destination(3);
    const invalidCount = destination(1);
    const complete = destination(1);
    graph.add(
      new GPUGeometryQuantization({
        mode: 'decode',
        bits: 2,
        featureOffsets: input('features', [0, 1, 2, 3]),
        partOffsets: input('parts', [0, 1, 2, 3]),
        wordOffsets: input('word-offsets', [0, 1, 3, 5]),
        byteCounts: input('byte-counts', [2, 5, 5]),
        // Each stream contains lattice point (2,0). The last uses the unrecognized version 3.
        words: input('words', [0x00000004, 0x04020080, 0, 0x04030080, 0]),
        parameters: importGraphBuffer(graph, 'extent', extent, 'float32', 4),
        output: {
          positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', 3),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 3),
          sourceFeatureRows: importGraphBuffer(graph, 'source-rows', destination(3), 'uint32', 3),
          status: {
            invalidCount: importGraphBuffer(graph, 'invalid-count', invalidCount, 'uint32', 1),
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      positions.write(Uint32Array.of(0, 0, 0, 0, 0xffffffff, 0xffffffff));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(positions)).toEqual([
        0x3eaaaaac, 0, 0x3eaaaaab, 0, 0xffffffff, 0xffffffff
      ]);
      expect(await readUint32(validity)).toEqual([1, 1, 0]);
      expect(await readUint32(invalidCount)).toEqual([1]);
      expect(await readUint32(complete)).toEqual([0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

it('withholds the cancellation triangle under version 2 reconstruction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    CANCELLATION_TRIANGLE,
    [-1, 0, 2, 3],
    [2],
    [0],
    'coverage',
    async fixture => {
      fixture.submit();
      expect(await fixture.readStatus()).toMatchObject({complete: 0, validity: [0]});
      expect((await fixture.readLevel(0)).byteCounts).toEqual([0]);
    }
  );
});

it('encodes version 2 and decodes the exact coordinates certified at zero tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const third = Math.fround(1 / 3);
  const features = [
    [
      {
        kind: 'shell',
        vertices: [
          [-1, 0],
          [third, 0],
          [1, 2],
          [-1, 0]
        ]
      }
    ]
  ] as const;
  await withCodec(
    device,
    features,
    [-1, 0, 1, 3],
    [2],
    [0],
    'coverage',
    async fixture => {
      fixture.submit();
      expect(await fixture.readStatus()).toMatchObject({complete: 1, validity: [1]});
      const level = await fixture.readLevel(0);
      expect(level.byteCounts).toEqual([11]);
      expect(level.words[0] & 0xffffff).toBe(0x020080);
      expect(level.positions).toEqual([-1, 0, third, 0, 1, 2, -1, 0]);
      expect(await fixture.readSavedPositions(8)).toEqual(level.positions);
      expect(level.errors).toEqual([0, 0, 0, 0]);
    },
    true
  );
});

it('keeps cyclic junction order when opposite rays bend apart on the grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    POINT_TOUCHING_TRIANGLES,
    PARCEL_EXTENT,
    [4],
    [0.75],
    'coverage',
    async fixture => {
      fixture.submit();
      expect(await fixture.readStatus()).toMatchObject({complete: 1, validity: [1, 1]});
      const level = await fixture.readLevel(0);
      const rings = readCoverageRings(level.positions, level.partOffsets);
      expect(rings).toEqual([
        [
          [4, 4],
          [2, 5],
          [2, 4],
          [4, 4]
        ],
        [
          [4, 4],
          [8, 3],
          [8, 5],
          [4, 4]
        ]
      ]);
      expect(inspectRingEdges(rings)).toEqual({invalidContacts: 0, sharedEdges: 0});
      expect(rings.map(ring => Math.sign(signedRingArea(ring)))).toEqual([1, 1]);
      expect(Math.abs(level.errors[0] - 0.5)).toBeLessThan(FLOAT_TOLERANCE);
    }
  );
});

it('combines a simplified square with a full parcel seam and certifies the resulting tile', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    SHIFTED_PARCELS_AND_SQUARE,
    PARCEL_EXTENT,
    [4],
    [1.125],
    'coverage',
    async fixture => {
      fixture.submit();
      expect(await fixture.readStatus()).toMatchObject({complete: 1, validity: [1, 1, 1]});
      const result = await fixture.readLevel(0);
      expect(result.partOffsets).toEqual([0, 6, 11, 17, 22]);
      const rings = readCoverageRings(result.positions, result.partOffsets);
      expect(inspectRingEdges(rings)).toEqual({invalidContacts: 0, sharedEdges: 2});
      expect(
        inspectSharedSourceChains(
          rings,
          SHIFTED_PARCELS_AND_SQUARE.flatMap(feature => feature.map(part => part.vertices))
        )
      ).toEqual({shared: 2, introduced: 0});
      expect(Math.abs(result.errors[0] - 0.375)).toBeLessThan(FLOAT_TOLERANCE);
      expect(Math.abs(result.errors[4] - 0.375)).toBeLessThan(FLOAT_TOLERANCE);
      expect(result.errors[8]).toBe(0);
    }
  );
});

it('withholds a new coincident edge between separate source components', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(
    device,
    DISJOINT_SNAP_CONTACT,
    PARCEL_EXTENT,
    [4],
    [0.5],
    'coverage',
    async fixture => {
      fixture.submit();
      expect(await fixture.readStatus()).toMatchObject({
        complete: 0,
        invalidCount: 0,
        validity: [0, 0]
      });
      expect((await fixture.readLevel(0)).byteCounts).toEqual([0, 0]);
    }
  );
});

it('rejects a simple snapped ring whose signed area reverses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(device, WINDING_FLIP, PARCEL_EXTENT, [4], [0], 'coverage', async fixture => {
    fixture.submit();
    expect(await fixture.readStatus()).toMatchObject({complete: 0, invalidCount: 0, validity: [0]});
    expect((await fixture.readLevel(0)).byteCounts).toEqual([0]);
  });
});

it('rejects an escaped hole even though its snapped boundary never meets the shell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCodec(device, ESCAPING_HOLE, [-5, -5, 26, 26], [5], [0], 'coverage', async fixture => {
    fixture.submit();
    expect(await fixture.readStatus()).toMatchObject({complete: 0, invalidCount: 0, validity: [0]});
    expect((await fixture.readLevel(0)).byteCounts).toEqual([0]);
  });
});

it('retains containment when a tolerance-sized shortcut could sweep over a hole', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {shell, hole} = SHORTCUT_OVER_HOLE;
  const features = [
    [
      {kind: 'shell', vertices: shell},
      {kind: 'hole', vertices: hole}
    ]
  ] as const;
  // The half-unit grid keeps the shell and enough of the hole distinct. Its three
  // corners snap to (4,5), (4,5.5), (4.5,5), inside the original ear.
  const extent = [0, 0, 15.5, 15.5] as const;
  await withCodec(device, features, extent, [5], [4.125], 'coverage', async fixture => {
    fixture.submit();
    expect(await fixture.readStatus()).toMatchObject({invalidCount: 0, validity: [1]});
    const level = await fixture.readLevel(0);
    const [outer, inner] = readCoverageRings(level.positions, level.partOffsets);
    expect(inspectRingEdges([outer, inner]).invalidContacts).toBe(0);
    expect(locateInRing(inner[0], outer)).toBe('inside');
    expect(Math.sign(signedRingArea(inner))).toBe(Math.sign(signedRingArea(hole)));
  });
});
