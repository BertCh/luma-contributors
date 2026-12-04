// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL} from '../../../src/raster-analysis/remote-sensing/raster-kernel-utils';
import {
  GPURasterSimilarityRegistration,
  type GPURasterSimilarityRegistrationTile
} from '../../../src/raster-analysis/similarity-registration/gpu-raster-similarity-registration';
import {getDecodePolarBody} from '../../../src/raster-analysis/similarity-registration/similarity-registration-kernels';
import {
  SIMILARITY_REGISTRATION_OPERATION,
  getGPURasterSimilarityRegistrationParameterValues
} from '../../../src/raster-analysis/similarity-registration/similarity-registration-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  PYRAMID_REGISTRATION_SIZE,
  PYRAMID_REGISTRATION_TRUTH,
  makePyramidRegistrationPair,
  measurePyramidTileOnCPU
} from './registration-pyramid-reference';
import {
  angleDistance,
  applyAffine,
  grid,
  landmarks,
  makePair,
  makeRegressionPair,
  regressions,
  scenarios,
  tiles,
  transformPoint,
  type SimilarityImages
} from './similarity-test-data';

type RegistrationResults = {
  transform: number[];
  affine: number[];
  confidence: number[];
  validity: number[];
  approximation: number[];
  unresolvedCount: number[];
  displacement: number[];
  tileConfidence: number[];
  residualError: number[];
  overlap: number[];
  tileValidity: number[];
  converged?: number[];
  iterationLimitReached?: number[];
};
type RegistrationRun = {
  run: () => Promise<RegistrationResults>;
  runWords: () => Promise<RegistrationResults>;
  writeParameters: (values: Float32Array) => void;
  writeImages: (images: Pick<SimilarityImages, 'reference' | 'moving'>) => void;
  writeMovingValidity: (values: Uint32Array) => void;
};

async function withRegistration(
  images: SimilarityImages,
  registrationGrid: GPURasterMetadata,
  namedTiles: readonly GPURasterSimilarityRegistrationTile[],
  minimumOverlapFraction: number,
  check: (registration: RegistrationRun) => Promise<void>,
  maximumPyramidLevels?: number
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, values.length)};
  };
  const output = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    id: string,
    format: Format,
    rows: number,
    words = 1
  ) => {
    // A spare leading element checks scalar-component addressing of offset packed views.
    const length = rows * words + 1;
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      view: graph.createDataView(handle, {format, length: rows, byteOffset: 4}),
      read: async () =>
        (
          await (format === 'uint32' ? readUint32(buffer, length) : readFloat32(buffer, length))
        ).slice(1),
      readWords: async () => (await readUint32(buffer, length)).slice(1)
    };
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const reference = input('reference', 'float32', images.reference);
    const moving = input('moving', 'float32', images.moving);
    const movingValidity = input('moving-validity', 'uint32', images.movingValidity);
    const referenceValidity = images.referenceValidity
      ? input('reference-validity', 'uint32', images.referenceValidity)
      : undefined;
    const parameters = input(
      'parameters',
      'float32',
      getGPURasterSimilarityRegistrationParameterValues({minimumOverlapFraction})
    );
    const tileCount = namedTiles.length;
    const refinementStatus =
      (maximumPyramidLevels ?? 1) > 1
        ? {
            converged: output('converged', 'uint32', 1),
            iterationLimitReached: output('iteration-limit-reached', 'uint32', 1)
          }
        : undefined;
    const views = {
      ...refinementStatus,
      transform: output('transform', 'float32x4', 1, 4),
      affine: output('affine', 'float32', 6),
      confidence: output('confidence', 'float32', 1),
      validity: output('validity', 'uint32', 1),
      approximation: output('approximation', 'uint32', 1),
      unresolvedCount: output('unresolved-count', 'uint32', 1),
      displacement: output('tile-displacement', 'float32x2', tileCount, 2),
      tileConfidence: output('tile-confidence', 'float32', tileCount),
      residualError: output('tile-error', 'float32', tileCount),
      overlap: output('tile-overlap', 'uint32', tileCount),
      tileValidity: output('tile-validity', 'uint32', tileCount)
    };
    const props = {
      grid: registrationGrid,
      reference: {
        id: 'reference',
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: reference.view},
        validity: referenceValidity?.view
      },
      moving: {
        id: 'moving',
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: moving.view},
        validity: movingValidity.view,
        ...images.movingCalibration
      },
      tiles: namedTiles,
      maximumPyramidLevels,
      parameters: parameters.view,
      output: {
        transform: views.transform.view,
        affine: views.affine.view,
        confidence: views.confidence.view,
        validity: views.validity.view,
        status: {
          approximation: views.approximation.view,
          unresolvedCount: views.unresolvedCount.view,
          ...(refinementStatus
            ? {
                converged: refinementStatus.converged.view,
                iterationLimitReached: refinementStatus.iterationLimitReached.view
              }
            : {})
        },
        tiles: {
          displacement: views.displacement.view,
          confidence: views.tileConfidence.view,
          residualError: views.residualError.view,
          overlap: views.overlap.view,
          validity: views.tileValidity.view
        }
      }
    };
    graph.add(new GPURasterSimilarityRegistration(props));
    const executable = graph.compile();
    compiled = executable;
    expect(executable.stats.logicalBufferBytes).toBeLessThan(64 * 1024 * 1024);
    await check({
      run: async () => {
        submitGraph(device, executable, undefined);
        const reads = await Promise.all(
          Object.entries(views).map(async ([key, view]) => [key, await view.read()] as const)
        );
        return Object.fromEntries(reads) as RegistrationResults;
      },
      runWords: async () => {
        submitGraph(device, executable, undefined);
        const reads = await Promise.all(
          Object.entries(views).map(async ([key, view]) => [key, await view.readWords()] as const)
        );
        return Object.fromEntries(reads) as RegistrationResults;
      },
      writeParameters: values => parameters.buffer.write(values),
      writeImages: images => {
        reference.buffer.write(images.reference);
        moving.buffer.write(images.moving);
      },
      writeMovingValidity: values => movingValidity.buffer.write(values)
    });
  } finally {
    compiled?.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
}

function expectGlobal(
  actual: RegistrationResults,
  expected: readonly number[],
  scaleTolerance = 0.02,
  translationTolerance = 0.5
): void {
  expect(actual.validity).toEqual([1]);
  expect(actual.approximation).toEqual([1]);
  const [scale, rotation, column, row] = actual.transform;
  expect(Math.abs(scale - expected[0])).toBeLessThanOrEqual(scaleTolerance);
  expect(angleDistance(rotation, expected[1])).toBeLessThanOrEqual(Math.PI / 90);
  expect(Math.abs(column - expected[2])).toBeLessThanOrEqual(translationTolerance);
  expect(Math.abs(row - expected[3])).toBeLessThanOrEqual(translationTolerance);
}

function expectUnresolved(actual: RegistrationResults, tileCount: number): void {
  expect(actual.validity).toEqual([0]);
  expect(actual.approximation).toEqual([0]);
  expect(actual.unresolvedCount).toEqual([tileCount]);
  expect(actual.transform).toEqual(Array(4).fill(NaN));
  expect(actual.affine).toEqual(Array(6).fill(NaN));
  expect(actual.confidence).toEqual([NaN]);
  expect(actual.displacement).toEqual(Array(tileCount * 2).fill(NaN));
  expect(actual.tileValidity).toEqual(Array(tileCount).fill(0));
  expect(actual.tileConfidence).toEqual(Array(tileCount).fill(NaN));
  expect(actual.residualError).toEqual(Array(tileCount).fill(NaN));
  expect(actual.overlap).toEqual(Array(tileCount).fill(0));
  if (actual.converged) expect(actual.converged).toEqual([0]);
  if (actual.iterationLimitReached) expect(actual.iterationLimitReached).toEqual([0]);
}

for (const scenario of scenarios) {
  it(`matches the CPU similarity oracle for ${scenario.name}`, {timeout: 60_000}, async () => {
    const images = makePair(scenario);
    await withRegistration(
      images,
      grid,
      tiles,
      0.5,
      async ({run, writeParameters, writeMovingValidity}) => {
        const actual = await run();
        expectGlobal(actual, scenario.oracle.transform);
        expectGlobal(actual, scenario.truth.transform);
        expect(Math.abs(actual.confidence[0] - scenario.oracle.confidence)).toBeLessThan(0.1);
        for (const [index, point] of landmarks.entries()) {
          const world = applyAffine(actual.affine, point);
          const composed = applyAffine(grid.affine, transformPoint(actual.transform, point));
          for (let axis = 0; axis < 2; axis++) {
            expect(world[axis]).toBeCloseTo(composed[axis], 3);
            expect(Math.abs(world[axis] - scenario.truth.worldPoints[index][axis])).toBeLessThan(5);
          }
        }
        if (!scenario.local) return;

        expect(actual.tileValidity).toEqual([1, 1, 1, 0]);
        expect(actual.unresolvedCount).toEqual([1]);
        for (const [index, expected] of scenario.oracle.tiles.entries()) {
          const shift = actual.displacement.slice(index * 2, index * 2 + 2);
          if (!expected) {
            expect(shift).toEqual([NaN, NaN]);
            expect(actual.tileConfidence[index]).toBeNaN();
            expect(actual.residualError[index]).toBeNaN();
            expect(actual.overlap[index]).toBe(0);
            continue;
          }
          expect(shift).toEqual(expected.displacement);
          expect(actual.overlap[index]).toBe(expected.overlap);
          expect(actual.tileConfidence[index]).toBeCloseTo(expected.confidence, 3);
          expect(actual.residualError[index]).toBeCloseTo(expected.residualError, 4);
        }

        // Invalid runtime settings and missing input overwrite every result on replay.
        const parameters = getGPURasterSimilarityRegistrationParameterValues();
        writeParameters(Float32Array.of(NaN, 0.2, 0.5));
        expectUnresolved(await run(), tiles.length);
        writeParameters(parameters);
        writeMovingValidity(new Uint32Array(images.movingValidity.length));
        expectUnresolved(await run(), tiles.length);
        writeMovingValidity(images.movingValidity);
        expect(await run()).toEqual(actual);
      }
    );
  });
}

for (const regression of regressions) {
  it(`matches the review regression for ${regression.kind}`, {timeout: 60_000}, async () => {
    const {kind, width, height, minimumOverlap, oracle} = regression;
    const registrationGrid: GPURasterMetadata = {
      ...grid,
      width,
      height,
      affine: kind === 'singular-affine' ? [1, 0, 0, 1, 2 ** -30, 0] : grid.affine
    };
    const images = makeRegressionPair(regression);
    await withRegistration(
      images,
      registrationGrid,
      regression.tiles,
      minimumOverlap,
      async ({run, writeImages}) => {
        const actual = await run();
        if (kind === 'singular-affine' || kind === 'flat' || kind === 'tied') {
          expectUnresolved(actual, regression.tiles.length);
          return;
        }
        if (!oracle.transform) throw new Error(`Missing CPU oracle transform for ${kind}`);
        expectGlobal(actual, oracle.transform, kind.startsWith('scale-') ? 0.008 : 0.02);
        if (kind === 'rectangle') {
          expect(actual.transform).toEqual([1, 0, 0, 0]);
          expect(actual.affine).toEqual([...grid.affine]);
        }
        if (kind === 'wrap-global') {
          expect(actual.transform).toEqual([1, 0, -64, 0]);
          expect(actual.affine).toEqual([3, 0.5, -92, -0.25, -2, 516]);
        }
        if (kind === 'quarter-turn') {
          expect(angleDistance(actual.transform[1], -Math.PI / 2)).toBeLessThan(1e-6);
          expect(actual.transform.slice(2)).toEqual([0, 0]);
        }
        if (kind === 'wrap-tile') {
          expect(actual.displacement).toEqual([-8, 0]);
          expect(actual.tileConfidence[0]).toBeGreaterThan(0.9);
        }
        if (kind === 'checkerboard-mask') {
          expect(actual.transform).toEqual([1, 0, 0, 0]);
          expect(actual.affine).toEqual([...grid.affine]);
        }
        if (kind === 'coarse-noise' || kind === 'scale-translation') {
          expect(actual.confidence[0]).toBeCloseTo(oracle.confidence!, 1);
          return;
        }
        if (kind === 'wrap-global') return;

        expect(actual.tileValidity).toEqual(oracle.tiles.map(tile => Number(tile !== null)));
        expect(actual.unresolvedCount).toEqual([oracle.tiles.filter(tile => tile === null).length]);
        for (const [row, tileResult] of oracle.tiles.entries()) {
          if (!tileResult) {
            expect(actual.displacement.slice(row * 2, row * 2 + 2)).toEqual([NaN, NaN]);
            expect(actual.residualError[row]).toBeNaN();
            continue;
          }
          const column = actual.displacement[row * 2];
          const line = actual.displacement[row * 2 + 1];
          if (kind === 'nonidentity-tile') {
            expect(Math.abs(column - 2)).toBeLessThanOrEqual(0.5);
            expect(Math.abs(line + 2)).toBeLessThanOrEqual(0.5);
            const tile = regression.tiles[row];
            const expectedSupport =
              (tile.width - Math.ceil(Math.abs(column))) *
              (tile.height - Math.ceil(Math.abs(line)));
            expect(actual.overlap[row]).toBe(expectedSupport);
            expect(Math.abs(actual.overlap[row] - tileResult.overlap)).toBeLessThanOrEqual(64);
            expect(Math.abs(actual.residualError[row] - tileResult.residualError)).toBeLessThan(
              0.05
            );
            expect(Math.abs(actual.tileConfidence[row] - tileResult.confidence)).toBeLessThan(0.1);
          } else {
            expect([column, line]).toEqual(tileResult.displacement);
            expect(actual.overlap[row]).toBe(tileResult.overlap);
            if (kind === 'scale-minimum' || kind === 'scale-maximum') {
              expect(Math.abs(actual.residualError[row] - tileResult.residualError)).toBeLessThan(
                0.025
              );
            } else {
              expect(actual.residualError[row]).toBeCloseTo(tileResult.residualError, 4);
            }
          }
        }
        if (kind === 'residual-range') {
          const [tile] = regression.tiles;
          const dimExterior = (values: Float32Array) =>
            values.map((value, index) => {
              const column = index % width;
              const row = Math.floor(index / width);
              const inside =
                column >= tile.column &&
                column < tile.column + tile.width &&
                row >= tile.row &&
                row < tile.row + tile.height;
              return inside ? value : value * 2 ** -140;
            });
          writeImages({
            reference: dimExterior(images.reference),
            moving: dimExterior(images.moving)
          });
          const dimmed = await run();
          expectGlobal(dimmed, [1, 0, 0, 0]);
          expect(dimmed.displacement).toEqual(actual.displacement);
          expect(dimmed.tileValidity).toEqual(actual.tileValidity);
          expect(dimmed.overlap).toEqual(actual.overlap);
          expect(dimmed.tileConfidence).toEqual(actual.tileConfidence);
          expect(dimmed.residualError).toEqual(actual.residualError);
          expect(dimmed.unresolvedCount).toEqual([0]);
        }
      }
    );
  });
}

it('clamps both endpoint phase bins and refuses the next bins beyond them', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const shift = createInputBuffer(device, Float32Array.of(25.75, 0));
  const output = createOutputBuffer(device, 2);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const polarShift = importGraphBuffer(graph, 'polar-shift', shift, 'float32x2', 1);
    const polar = importGraphBuffer(graph, 'polar', output, 'float32', 2);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'endpoint-polar-decoder',
        operation: SIMILARITY_REGISTRATION_OPERATION,
        invocationCount: 1,
        bindings: [binding('polarShift', polarShift), binding('polar', polar, 'read_write')],
        declarations: RASTER_FINITE_WGSL,
        body: getDecodePolarBody(128, 128)
      })
    );
    compiled = graph.compile();
    for (const [columnShift, scale] of [
      [25.75, 0.5],
      [-25.75, 2],
      [25.875, NaN],
      [-25.875, NaN]
    ]) {
      shift.write(Float32Array.of(columnShift, 0));
      submitGraph(device, compiled, undefined);
      expect((await readFloat32(output, 2))[0]).toBe(scale);
    }
  } finally {
    compiled?.destroy();
    shift.destroy();
    output.destroy();
  }
});

it('recovers a large translation with rotation and scale through three Gaussian levels', {
  timeout: 60_000
}, async () => {
  const images = makePyramidRegistrationPair();
  const registrationGrid = {
    ...grid,
    width: PYRAMID_REGISTRATION_SIZE,
    height: PYRAMID_REGISTRATION_SIZE
  };
  const namedTiles = [{id: 'features', column: 32, row: 32, width: 64, height: 64}];
  await withRegistration(
    images,
    registrationGrid,
    namedTiles,
    0.4,
    async ({run, writeMovingValidity, writeParameters}) => {
      const actual = await run();
      expectGlobal(actual, PYRAMID_REGISTRATION_TRUTH, 0.025, 0.8);
      expect(actual.confidence[0]).toBeGreaterThanOrEqual(0.12);
      for (const point of [
        [53.5, 59.5],
        [72.5, 50.5],
        [61.5, 83.5]
      ]) {
        const expected = applyAffine(
          registrationGrid.affine,
          transformPoint(PYRAMID_REGISTRATION_TRUTH, point, PYRAMID_REGISTRATION_SIZE / 2)
        );
        const position = applyAffine(actual.affine, point);
        expect(Math.abs(position[0] - expected[0])).toBeLessThan(4);
        expect(Math.abs(position[1] - expected[1])).toBeLessThan(4);
      }

      expect(actual.tileValidity).toEqual([1]);
      expect(actual.unresolvedCount).toEqual([0]);
      expect(actual.tileConfidence[0]).toBeGreaterThanOrEqual(0.2);
      const tile = measurePyramidTileOnCPU(
        images,
        namedTiles[0],
        actual.transform,
        actual.displacement
      );
      expect(actual.overlap).toEqual([tile.overlap]);
      expect(Math.abs(actual.residualError[0] - tile.residualError)).toBeLessThan(1e-4);

      writeMovingValidity(new Uint32Array(images.movingValidity.length));
      expectUnresolved(await run(), namedTiles.length);
      writeMovingValidity(images.movingValidity);
      writeParameters(Float32Array.of(NaN, 0.2, 0.4));
      expectUnresolved(await run(), namedTiles.length);
      writeParameters(
        getGPURasterSimilarityRegistrationParameterValues({minimumOverlapFraction: 0.4})
      );
      expect(await run()).toEqual(actual);
    },
    3
  );
});

for (const kind of ['wrap-global', 'coarse-noise'] as const) {
  it(`publishes the same raw legacy words for both options on ${kind}`, {
    timeout: 60_000
  }, async () => {
    const regression = regressions.find(candidate => candidate.kind === kind);
    if (!regression?.oracle.transform) throw new Error(`Missing legacy fixture for ${kind}`);
    const registrationGrid = {...grid, width: regression.width, height: regression.height};
    const images = makeRegressionPair(regression);
    const capture = async (maximumPyramidLevels?: number) => {
      let words: RegistrationResults | undefined;
      await withRegistration(
        images,
        registrationGrid,
        regression.tiles,
        regression.minimumOverlap,
        async ({runWords}) => {
          words = await runWords();
        },
        maximumPyramidLevels
      );
      if (!words) throw new Error(`Missing raw registration words for ${kind}`);
      return words;
    };
    const omitted = await capture();
    const explicit = await capture(1);
    expect(explicit).toEqual(omitted);
    expect(explicit.validity).toEqual([1]);
    const baseline = import.meta.env['VITE_SIMILARITY_LEGACY_WORDS'] as string | undefined;
    if (baseline && baseline !== 'capture') {
      const recorded = JSON.parse(baseline) as Record<string, RegistrationResults>;
      expect(explicit).toEqual(recorded[kind]);
    } else if (baseline === 'capture') {
      // Keyed JSON for comparing adapters and revisions without decoding floating words.
      console.info(`SIMILARITY_LEGACY_WORDS ${JSON.stringify({[kind]: omitted})}`);
    }
    if (kind === 'wrap-global') {
      const transform = Float32Array.of(1, 0, -64, 0);
      expect(explicit.transform).toEqual(Array.from(new Uint32Array(transform.buffer)));
    }
  });
}

it('retries on the input grid when checkerboard validity blanks the Gaussian level', {
  timeout: 60_000
}, async () => {
  const regression = regressions.find(candidate => candidate.kind === 'checkerboard-mask');
  if (!regression) throw new Error('Missing checkerboard mask fixture');
  const registrationGrid = {...grid, width: regression.width, height: regression.height};
  await withRegistration(
    makeRegressionPair(regression),
    registrationGrid,
    regression.tiles,
    regression.minimumOverlap,
    async ({run}) => {
      const actual = await run();
      expect(actual.validity).toEqual([1]);
      expect(actual.transform).toEqual([1, 0, 0, 0]);
      // The checkerboard has paired values but no complete gradient stencil.
      expect(actual.converged).toEqual([0]);
      expect(actual.iterationLimitReached).toEqual([0]);
    },
    2
  );
});

it('converges at identity despite a radiometric offset larger than the gain cap', {
  timeout: 60_000
}, async () => {
  const regression = regressions.find(candidate => candidate.kind === 'checkerboard-mask');
  if (!regression) throw new Error('Missing textured fixture');
  const {reference} = makeRegressionPair(regression);
  const maximum = reference.reduce((largest, value) => Math.max(largest, value), 0);
  const centered = reference.map(value => (2 * value) / maximum - 1);
  const images = {
    reference: centered,
    moving: centered.map(value => value + 100),
    movingValidity: new Uint32Array(centered.length).fill(1)
  };
  const registrationGrid = {...grid, width: regression.width, height: regression.height};
  await withRegistration(
    images,
    registrationGrid,
    regression.tiles,
    0.5,
    async ({run}) => {
      const actual = await run();
      expectGlobal(actual, [1, 0, 0, 0], 0.001, 0.125);
      expect(actual.converged).toEqual([1]);
      expect(actual.iterationLimitReached).toEqual([0]);
    },
    2
  );
});
