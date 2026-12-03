// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUAntimeridianLineCut} from '../../../src/gpu-spatial-analysis/geometry-capabilities/gpu-antimeridian-line-cut';
import {GPUPolygonOverlayWithMembership} from '../../../src/gpu-spatial-analysis/geometry-capabilities/gpu-polygon-overlay-with-membership';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {withTestResourceCleanup} from '../geometry-refinement/geometry-output-review-test-utils';
import {
  makeCutOutput,
  makeOverlayOutput,
  packRectangles,
  type AllocateView,
  type FixtureFormat
} from './geometry-capabilities-fixtures';
import {
  CUT_LINES,
  LEFT_RECTANGLES,
  RIGHT_RECTANGLES,
  cutLinesOnCPU,
  rectangleMembershipOnCPU,
  type Rectangle
} from './geometry-capabilities-oracle';

function makeFixture(device: Device, resources: {destroy(): void}[]) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  function save(name: string, buffer: Buffer) {
    resources.push(buffer);
    buffers.set(name, buffer);
    return buffer;
  }
  const components = (format: FixtureFormat) =>
    format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
  const allocate: AllocateView = (name, format, length) =>
    importGraphBuffer(
      graph,
      name,
      save(name, createOutputBuffer(device, length * components(format))),
      format,
      length
    );
  const input = <Format extends FixtureFormat>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) =>
    importGraphBuffer(
      graph,
      name,
      save(name, createInputBuffer(device, values)),
      format,
      values.length / components(format)
    );
  const buffer = (name: string) => buffers.get(name)!;
  const scalar = async (name: string) => (await readUint32(buffer(name), 1))[0];
  return {graph, allocate, input, buffer, scalar};
}

it.each([
  {pieceCapacity: 12, vertexCapacity: 32},
  {pieceCapacity: 12, vertexCapacity: 6},
  {pieceCapacity: 1, vertexCapacity: 32}
])('cuts open lines within piece capacity $pieceCapacity and vertex capacity $vertexCapacity', async ({
  pieceCapacity,
  vertexCapacity
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const fixture = makeFixture(device, resources);
    const {graph, allocate, input, buffer, scalar} = fixture;
    const inputOffsets = [0];
    for (const line of CUT_LINES) inputOffsets.push(inputOffsets.at(-1)! + line.length);
    const inputPositions = Float32Array.from([
      ...CUT_LINES.flatMap(line => line.flat()),
      NaN,
      999 // Unused backing capacity must not participate in validation.
    ]);
    graph.add(
      new GPUAntimeridianLineCut({
        positions: input('positions', 'float32x2', inputPositions),
        lineOffsets: input('line-offsets', 'uint32', Uint32Array.from(inputOffsets)),
        output: makeCutOutput(allocate, pieceCapacity, vertexCapacity)
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    const expected = cutLinesOnCPU(CUT_LINES);
    const requiredVertexCount = expected.reduce(
      (count, piece) => count + piece.positions.length,
      0
    );
    const retained: typeof expected = [];
    const offsets = [0];
    for (const piece of expected) {
      const end = offsets.at(-1)! + piece.positions.length;
      if (retained.length === pieceCapacity || end > vertexCapacity) break;
      retained.push(piece);
      offsets.push(end);
    }
    const vertexCount = offsets.at(-1)!;
    const count = retained.length;
    const expectCurrent = async () => {
      expect(await scalar('count')).toBe(count);
      expect(await scalar('required-count')).toBe(expected.length);
      expect(await scalar('vertex-count')).toBe(vertexCount);
      expect(await scalar('required-vertex-count')).toBe(requiredVertexCount);
      expect(await scalar('overflow')).toBe(Number(count !== expected.length));
      expect(await scalar('invalid-count')).toBe(0);
      expect(await scalar('complete')).toBe(Number(count === expected.length));
      expect(await readUint32(buffer('output-offsets'))).toEqual([
        ...offsets,
        ...Array(pieceCapacity - count).fill(vertexCount)
      ]);
      expect(await readUint32(buffer('source-rows'))).toEqual([
        ...retained.map(piece => piece.source),
        ...Array(pieceCapacity - count).fill(0xffffffff)
      ]);
      const actualPositions = await readFloat32(buffer('output-positions'), 2 * vertexCount);
      const expectedPositions = retained.flatMap(piece => piece.positions.flat());
      actualPositions.forEach((value, word) => {
        expect(Number.isFinite(value)).toBe(true);
        expect(Math.abs(value - expectedPositions[word])).toBeLessThanOrEqual(2e-5);
      });
    };
    submitGraph(device, compiled);
    await expectCurrent();

    if (vertexCapacity === 32 && pieceCapacity === 12) {
      // An invalid live coordinate and a descending offset are each diagnosed on replay.
      const expectInvalid = async () => {
        expect(await scalar('invalid-count')).toBe(1);
        for (const name of [
          'count',
          'required-count',
          'vertex-count',
          'required-vertex-count',
          'overflow',
          'complete'
        ])
          expect(await scalar(name)).toBe(0);
        expect(await readUint32(buffer('output-offsets'))).toEqual(
          Array(pieceCapacity + 1).fill(0)
        );
        expect(await readUint32(buffer('source-rows'))).toEqual(
          Array(pieceCapacity).fill(0xffffffff)
        );
      };
      const invalidPositions = inputPositions.slice();
      invalidPositions[0] = 181;
      buffer('positions').write(invalidPositions);
      submitGraph(device, compiled);
      await expectInvalid();

      buffer('positions').write(inputPositions);
      const invalidOffsets = Uint32Array.from(inputOffsets);
      invalidOffsets[2] = inputOffsets[1] - 1;
      buffer('line-offsets').write(invalidOffsets);
      submitGraph(device, compiled);
      await expectInvalid();

      buffer('line-offsets').write(Uint32Array.from(inputOffsets));
      submitGraph(device, compiled);
      await expectCurrent();

      // The exact raw longitude step exceeds 180, but f32 rounds its subtraction to 180.
      const shortCrossing = inputPositions.slice();
      shortCrossing.set([180 - 2 ** -16, 0, -(2 ** -16 + 2 ** -18), 30]);
      buffer('positions').write(shortCrossing);
      const oneEdge = Uint32Array.from(inputOffsets, (_, row) => (row === 0 ? 0 : 2));
      buffer('line-offsets').write(oneEdge);
      submitGraph(device, compiled);
      expect(await scalar('complete')).toBe(1);
      expect(await scalar('count')).toBe(2);
      expect(await scalar('vertex-count')).toBe(4);
      const crossing = await readFloat32(buffer('output-positions'), 8);
      expect([crossing[2], crossing[4]]).toEqual([180, -180]);
      expect(crossing[3]).toBe(crossing[5]);

      // A stored subnormal may flush to zero in a comparison, changing the hemisphere.
      shortCrossing.set([-180, 0, 2 ** -149, 10]);
      buffer('positions').write(shortCrossing);
      submitGraph(device, compiled);
      await expectInvalid();

      // The adjacent supported range has a positive sign even when 180 + longitude rounds to 180.
      shortCrossing[2] = 2 ** -126;
      buffer('positions').write(shortCrossing);
      submitGraph(device, compiled);
      expect(await scalar('invalid-count')).toBe(0);
      expect(await scalar('complete')).toBe(1);
      expect(await scalar('count')).toBe(1);
      expect(await readFloat32(buffer('output-positions'), 4)).toEqual([180, 0, 2 ** -126, 10]);

      buffer('line-offsets').write(new Uint32Array(inputOffsets.length));
      submitGraph(device, compiled);
      expect(await scalar('complete')).toBe(1);
      expect(await scalar('count')).toBe(0);
      expect(await scalar('required-vertex-count')).toBe(0);
    }
  });
});

it('maps both operand relations to two spatially distinct polygons and clears matches on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const {graph, allocate, input, buffer, scalar} = makeFixture(device, resources);
    const leftRectangles: readonly Rectangle[] = [
      [0, 0, 5, 4],
      [10, 0, 15, 4]
    ];
    const rightRectangles: readonly Rectangle[] = [
      [12, 2, 17, 6],
      [2, -2, 7, 2]
    ];
    const polygons = (name: string, rectangles: readonly Rectangle[]) => {
      const packed = packRectangles(rectangles);
      return {
        kind: 'polygons' as const,
        positions: input(`${name}-positions`, 'float32x2', packed.positions),
        featureOffsets: input(`${name}-features`, 'uint32', packed.featureOffsets),
        polygonOffsets: input(`${name}-polygons`, 'uint32', packed.polygonOffsets),
        ringOffsets: input(`${name}-rings`, 'uint32', packed.ringOffsets)
      };
    };
    graph.add(
      new GPUPolygonOverlayWithMembership({
        left: polygons('left', leftRectangles),
        right: polygons('right', rightRectangles),
        operation: 'intersection',
        vertexTolerance: 1 / 64,
        capacity: {intersections: 128, nodedSegments: 256},
        output: makeOverlayOutput(allocate, 4)
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(2);
    expect(await scalar('overlay-overflow')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);

    // Each hand-clipped rectangle contributes one feature, one polygon and one ring.
    expect(await readUint32(buffer('overlay-features'), 3)).toEqual([0, 1, 2]);
    expect(await readUint32(buffer('overlay-polygons'), 3)).toEqual([0, 1, 2]);
    const ringOffsets = await readUint32(buffer('overlay-rings'), 3);
    expect(ringOffsets[0]).toBe(0);
    expect(ringOffsets[1]).toBeGreaterThanOrEqual(4);
    expect(ringOffsets[2] - ringOffsets[1]).toBeGreaterThanOrEqual(4);
    const positions = await readFloat32(buffer('overlay-positions'), 2 * ringOffsets[2]);
    const expectedBounds: readonly Rectangle[] = [
      [2, 0, 5, 2],
      [12, 2, 15, 4]
    ];
    const leftRowsByOutput = [0, 1].map(row => {
      const longitudes: number[] = [];
      const latitudes: number[] = [];
      for (let vertex = ringOffsets[row]; vertex < ringOffsets[row + 1]; vertex++) {
        longitudes.push(positions[2 * vertex]);
        latitudes.push(positions[2 * vertex + 1]);
      }
      const bounds = [
        Math.min(...longitudes),
        Math.min(...latitudes),
        Math.max(...longitudes),
        Math.max(...latitudes)
      ];
      return expectedBounds.findIndex(rectangle =>
        rectangle.every((value, index) => value === bounds[index])
      );
    });
    expect([...leftRowsByOutput].sort()).toEqual([0, 1]);
    for (const operand of ['left', 'right']) {
      const prefix = `membership-${operand}`;
      expect(await scalar(`${prefix}-count`)).toBe(2);
      expect(await scalar(`${prefix}-required`)).toBe(2);
      expect(await scalar(`${prefix}-complete`)).toBe(1);
      expect(await readUint32(buffer(`${prefix}-output-rows`), 2)).toEqual([0, 1]);
      expect(await readUint32(buffer(`${prefix}-source-rows`), 2)).toEqual(
        leftRowsByOutput.map(row => (operand === 'left' ? row : 1 - row))
      );
    }

    buffer('right-positions').write(
      packRectangles([
        [40, 0, 45, 4],
        [50, 0, 55, 4]
      ]).positions
    );
    submitGraph(device, compiled);
    expect(await scalar('overlay-count')).toBe(0);
    for (const operand of ['left', 'right']) {
      const prefix = `membership-${operand}`;
      expect(await scalar(`${prefix}-count`)).toBe(0);
      expect(await scalar(`${prefix}-required`)).toBe(0);
      expect(await scalar(`${prefix}-complete`)).toBe(1);
    }
  });
});

it.each([
  ['difference', 32, 4, 128, 0, 0],
  ['difference', 32, 1, 128, 1, 0],
  ['difference', 1, 4, 128, 0, 1],
  ['difference', 32, 4, 1, 0, 0],
  ['dissolve', 32, 4, 128, 0, 0]
] as const)('preserves %s membership with candidate, pair and boundary capacities %i, %i and %i', async (operation, candidateCapacity, pairCapacity, boundaryCapacity, expectedOverflow, expectedCandidateOverflow) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources: {destroy(): void}[] = [];
  await withTestResourceCleanup(resources, async () => {
    const {graph, allocate, input, buffer, scalar} = makeFixture(device, resources);
    const polygons = (name: string, rectangles: readonly Rectangle[]) => {
      const packed = packRectangles(rectangles);
      return {
        kind: 'polygons' as const,
        positions: input(`${name}-positions`, 'float32x2', packed.positions),
        featureOffsets: input(`${name}-features`, 'uint32', packed.featureOffsets),
        polygonOffsets: input(`${name}-polygons`, 'uint32', packed.polygonOffsets),
        ringOffsets: input(`${name}-rings`, 'uint32', packed.ringOffsets),
        // A value unrelated to the row index makes accidental ID substitution visible.
        sourceIds: input(
          `${name}-identities`,
          'uint32',
          Uint32Array.from(rectangles, (_, row) => 91 + row)
        )
      };
    };
    const binary = operation === 'difference';
    graph.add(
      new GPUPolygonOverlayWithMembership({
        left: polygons('left', LEFT_RECTANGLES),
        right: binary ? polygons('right', RIGHT_RECTANGLES) : undefined,
        operation,
        vertexTolerance: 1 / 64,
        capacity: {intersections: 128, nodedSegments: 256},
        candidateCapacity: {left: candidateCapacity},
        output: makeOverlayOutput(allocate, pairCapacity, binary, boundaryCapacity)
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    if (boundaryCapacity === 1) {
      expect(await scalar('overlay-overflow')).toBe(1);
      for (const operand of ['left', 'right']) {
        expect(await scalar(`membership-${operand}-candidate-overflow`)).toBe(1);
        expect(await scalar(`membership-${operand}-complete`)).toBe(0);
      }
      return;
    }
    expect(await scalar('overlay-count')).toBe(1);
    expect(await scalar('overlay-overflow')).toBe(0);
    expect(await scalar('overlay-candidate-overflow')).toBe(0);

    const readMembership = async (operand: 'left' | 'right') => {
      const prefix = `membership-${operand}`;
      const count = await scalar(`${prefix}-count`);
      if (count === 0) return [];
      const rows = await readUint32(buffer(`${prefix}-output-rows`), count);
      const sources = await readUint32(buffer(`${prefix}-source-rows`), count);
      return rows.map((row, index) => [row, sources[index]]);
    };
    const holes = binary ? RIGHT_RECTANGLES : [];
    const expectedLeft = rectangleMembershipOnCPU(LEFT_RECTANGLES[0], holes, LEFT_RECTANGLES);
    const retained = expectedCandidateOverflow ? expectedLeft.slice(0, 1) : expectedLeft;
    expect(await readMembership('left')).toEqual(retained.slice(0, pairCapacity));
    expect(await scalar('membership-left-required')).toBe(retained.length);
    expect(await scalar('membership-left-overflow')).toBe(expectedOverflow);
    expect(await scalar('membership-left-candidate-overflow')).toBe(expectedCandidateOverflow);
    expect(await scalar('membership-left-uncertain')).toBe(0);
    expect(await scalar('membership-left-complete')).toBe(
      Number(!(expectedOverflow || expectedCandidateOverflow))
    );
    if (binary) {
      const expectedRight = rectangleMembershipOnCPU(LEFT_RECTANGLES[0], holes, RIGHT_RECTANGLES);
      expect(await readMembership('right')).toEqual(expectedRight);
      expect(await scalar('membership-right-required')).toBe(0);
      expect(await scalar('membership-right-complete')).toBe(1);
    }
  });
});
