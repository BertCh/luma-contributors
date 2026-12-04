// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatFromTriplet,
  type GPUSplatFromTripletOutput
} from '../../../src/splat-analysis/operations/splat-triplet/gpu-splat-from-triplet';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {AT_ANGULAR_THRESHOLD, TRIPLET_MOTION_CASES} from './splat-triplet-motion-fixtures';
import {measureTripletMotionOnCPU} from './splat-triplet-motion-reference';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;

function makeDecodeDestinations(fixture: SpatialFixture, rowCount: number) {
  const columns = {
    positions: fixture.view('float32x3', new Float32Array(3 * rowCount).fill(NaN), 4),
    covariance: fixture.view('float32x3', new Float32Array(6 * rowCount).fill(NaN), 8),
    normals: fixture.view('float32x3', new Float32Array(3 * rowCount).fill(NaN), 12),
    validity: fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 4),
    degenerate: fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 8),
    materialIds: fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 4),
    sourceIds: fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 8),
    invalidCount: fixture.view('uint32', Uint32Array.of(0xffffffff), 4),
    unresolvedCount: fixture.view('uint32', Uint32Array.of(0xffffffff), 8)
  };
  const output: GPUSplatFromTripletOutput = {
    positions: columns.positions.view,
    covariance: columns.covariance.view,
    normals: columns.normals.view,
    validity: columns.validity.view,
    degenerate: columns.degenerate.view,
    materialIds: columns.materialIds.view,
    sourceIds: columns.sourceIds.view,
    status: {invalidCount: columns.invalidCount.view, unresolvedCount: columns.unresolvedCount.view}
  };
  async function readWords() {
    function readColumn(name: keyof typeof columns) {
      const {buffer, view} = columns[name];
      return readIntegers(buffer, view.byteOffset);
    }
    const [
      positions,
      covariance,
      normals,
      validity,
      degenerate,
      materialIds,
      sourceIds,
      invalidCount,
      unresolvedCount
    ] = await Promise.all([
      readColumn('positions'),
      readColumn('covariance'),
      readColumn('normals'),
      readColumn('validity'),
      readColumn('degenerate'),
      readColumn('materialIds'),
      readColumn('sourceIds'),
      readColumn('invalidCount'),
      readColumn('unresolvedCount')
    ]);
    return {
      positions,
      covariance,
      normals,
      validity,
      degenerate,
      materialIds,
      sourceIds,
      invalidCount,
      unresolvedCount
    } satisfies Record<keyof typeof columns, number[]>;
  }
  return {output, readWords};
}

it('measures ordered deformations and rewrites diagnostics on reference and mask replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = TRIPLET_MOTION_CASES.length;
    const sourceIds = Array.from({length: rowCount}, (_, row) => 0x80000000 + row);
    const materialIds = Array.from({length: rowCount}, (_, row) => 100 - row);
    materialIds[0] = 0xffffffff;
    const deformedRows = TRIPLET_MOTION_CASES.map((row, index) => ({
      points: row.deformed,
      sourceId: sourceIds[index],
      mask: row.deformedMask ?? 1
    }));
    const referenceRows = TRIPLET_MOTION_CASES.map((row, index) => ({
      points: row.reference,
      sourceId: row.differentSource ? index : sourceIds[index],
      mask: row.referenceMask ?? 1
    }));
    const pointWords = (rows: typeof deformedRows) =>
      Float32Array.from(rows.flatMap(row => row.points.flat()));
    const deformedPoints = fixture.view('float32x3', pointWords(deformedRows), 4);
    const referencePoints = fixture.view('float32x3', pointWords(referenceRows), 8);
    const deformedIds = fixture.view('uint32', Uint32Array.from(sourceIds), 12);
    const referenceIds = fixture.view(
      'uint32',
      Uint32Array.from(referenceRows, row => row.sourceId),
      4
    );
    const deformedMask = fixture.view(
      'uint32',
      Uint32Array.from(deformedRows, row => row.mask),
      8
    );
    const referenceMask = fixture.view(
      'uint32',
      Uint32Array.from(referenceRows, row => row.mask),
      12
    );
    const materials = fixture.view('uint32', Uint32Array.from(materialIds), 4);
    const motionVectors = fixture.view('float32x3', new Float32Array(9 * rowCount).fill(NaN), 12);
    const motionStatus = fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff), 8);
    const deformed = {
      positions: deformedPoints.view,
      sourceIds: deformedIds.view,
      materialIds: materials.view,
      mask: deformedMask.view
    };
    const referenceTriplets = {
      positions: referencePoints.view,
      sourceIds: referenceIds.view,
      mask: referenceMask.view
    };
    const baseline = makeDecodeDestinations(fixture, rowCount);
    const enhanced = makeDecodeDestinations(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatFromTriplet({
        id: 'decode-baseline',
        triplets: deformed,
        output: baseline.output
      })
    );
    fixture.graph.add(
      new GPUSplatFromTriplet({
        id: 'decode-motion',
        triplets: deformed,
        referenceTriplets,
        output: {
          ...enhanced.output,
          motion: {vectors: motionVectors.view, rowStatus: motionStatus.view}
        }
      })
    );

    async function expectMotion(current: typeof deformedRows, original: typeof referenceRows) {
      const expected = current.map((row, index) => measureTripletMotionOnCPU(row, original[index]));
      const [vectors, status, enhancedWords, baselineWords] = await Promise.all([
        readFloats(motionVectors.buffer, motionVectors.view.byteOffset),
        readIntegers(motionStatus.buffer, motionStatus.view.byteOffset),
        enhanced.readWords(),
        baseline.readWords()
      ]);
      expect(status).toEqual(expected.map(row => row.rowStatus));
      const expectedVectors = expected.flatMap(row => row.vectors.flat());
      expect(vectors).toHaveLength(expectedVectors.length);
      for (const [index, value] of vectors.entries()) {
        expect(Number.isFinite(value), `vector word ${index}`).toBe(true);
        expect(
          Math.abs(value - expectedVectors[index]),
          `vector word ${index}`
        ).toBeLessThanOrEqual(1e-6);
      }
      // Compare bits for Gaussian geometry, status and both ID columns with and without motion.
      expect(enhancedWords).toEqual(baselineWords);
      expect(enhancedWords.sourceIds).toEqual(sourceIds);
      expect(enhancedWords.materialIds).toEqual(materialIds);
      return enhancedWords;
    }

    await fixture.run();
    const initial = await expectMotion(deformedRows, referenceRows);
    expect(initial.invalidCount).toEqual([2]);
    expect(initial.unresolvedCount).toEqual([7]);
    // Translation row. Literal float32 words independently pin the inherited decode layout.
    const normalizeZeroWord = (word: number) => (word === 0x80000000 ? 0 : word);
    expect(initial.positions.slice(0, 3)).toEqual([0x40e00000, 0xc0800000, 0x40c00000]);
    expect(initial.covariance.slice(0, 6).map(normalizeZeroWord)).toEqual([
      0x40800000, 0, 0, 0x41100000, 0, 0
    ]);
    expect(initial.normals.slice(0, 3).map(normalizeZeroWord)).toEqual([0, 0, 0x3f800000]);
    expect((await readIntegers(motionVectors.buffer)).slice(0, 3)).toEqual([0, 0, 0]);
    expect((await readIntegers(motionStatus.buffer)).slice(0, 2)).toEqual([0, 0]);

    // Reverse the translation and mask its first row. All other rows recover valid comparisons,
    // including the rows whose ID, reference geometry or deformation was previously unusable.
    const translation = TRIPLET_MOTION_CASES[0];
    const replayDeformed = deformedRows.map(row => ({
      ...row,
      points: translation.reference,
      mask: 1
    }));
    const replayReference = replayDeformed.map((row, index) => ({
      ...row,
      points: translation.deformed,
      mask: index === 0 ? 0 : 1
    }));
    deformedPoints.buffer.write(pointWords(replayDeformed), deformedPoints.view.byteOffset);
    referencePoints.buffer.write(pointWords(replayReference), referencePoints.view.byteOffset);
    referenceIds.buffer.write(Uint32Array.from(sourceIds), referenceIds.view.byteOffset);
    deformedMask.buffer.write(
      Uint32Array.from(replayDeformed, row => row.mask),
      deformedMask.view.byteOffset
    );
    referenceMask.buffer.write(
      Uint32Array.from(replayReference, row => row.mask),
      referenceMask.view.byteOffset
    );
    await fixture.run();
    const replay = await expectMotion(replayDeformed, replayReference);
    expect(replay.invalidCount).toEqual([0]);
    expect(replay.unresolvedCount).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the decoder row status at the angular threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = TRIPLET_MOTION_CASES[0].reference;
    const points = fixture.view(
      'float32x3',
      Float32Array.from(AT_ANGULAR_THRESHOLD.flat()),
      4
    ).view;
    const referencePoints = fixture.view('float32x3', Float32Array.from(reference.flat()), 8).view;
    const sourceIds = fixture.view('uint32', Uint32Array.of(93)).view;
    const materialIds = fixture.view('uint32', Uint32Array.of(7)).view;
    const {output, readWords} = makeDecodeDestinations(fixture, 1);
    const vectors = fixture.view('float32x3', new Float32Array(9).fill(NaN));
    const status = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatFromTriplet({
        triplets: {positions: points, sourceIds, materialIds},
        referenceTriplets: {positions: referencePoints, sourceIds},
        output: {...output, motion: {vectors: vectors.view, rowStatus: status.view}}
      })
    );
    await fixture.run();
    const decoded = await readWords();
    const [validity] = decoded.validity;
    const [degenerate] = decoded.degenerate;
    const [invalidCount] = decoded.invalidCount;
    for (const word of [validity, degenerate, invalidCount]) expect([0, 1]).toContain(word);
    expect(validity + degenerate + invalidCount).toBe(1);
    // A legal evaluation order can change the decoder's threshold decision on this input.
    expect(await readIntegers(status.buffer)).toEqual([validity ? 3 : degenerate ? 5 : 8]);
    const expectedVectors = validity
      ? [-2, 1, -4, -1, 0, 0, 0, 2 ** -12 - 3, 5 * 2 ** -26]
      : [degenerate ? -2 : 0, degenerate ? 1 : 0, degenerate ? -4 : 0, 0, 0, 0, 0, 0, 0];
    const measured = await readFloats(vectors.buffer);
    expect(measured).toHaveLength(expectedVectors.length);
    for (const [index, value] of measured.entries()) {
      expect(Math.abs(value - expectedVectors[index])).toBeLessThanOrEqual(1e-6);
    }
  } finally {
    fixture.destroy();
  }
});

it('accepts shared read-only reference views and certifies zero motion for an unmasked triplet', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const points = TRIPLET_MOTION_CASES[0].reference;
    const positions = fixture.view('float32x3', Float32Array.from(points.flat()), 4).view;
    const sourceIds = fixture.view('uint32', Uint32Array.of(93), 4).view;
    const materialIds = fixture.view('uint32', Uint32Array.of(7)).view;
    const {output} = makeDecodeDestinations(fixture, 1);
    const vectors = fixture.view('float32x3', new Float32Array(9).fill(NaN));
    const status = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatFromTriplet({
        triplets: {positions, sourceIds, materialIds},
        referenceTriplets: {positions, sourceIds},
        output: {...output, motion: {vectors: vectors.view, rowStatus: status.view}}
      })
    );
    await fixture.run();
    expect((await readFloats(vectors.buffer)).map(Math.abs)).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0]);
    expect(await readIntegers(status.buffer)).toEqual([3]);
  } finally {
    fixture.destroy();
  }
});
