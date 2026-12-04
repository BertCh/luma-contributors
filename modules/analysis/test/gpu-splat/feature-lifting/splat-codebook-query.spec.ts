// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatCodebookEncode,
  GPUSplatCodebookQuery
} from '../../../src/splat-analysis/feature-lifting/codebook-query/index';
import {GPUSplatFeatureLifting} from '../../../src/splat-analysis/feature-lifting/gpu-splat-feature-lifting';
import {GPUSplatFrame} from '../../../src/splat-analysis/operations/gpu-splat-frame';
import {getGPUSplatCameraParameterValues} from '../../../src/splat-analysis/operations/splat-camera';
import {GPU_SPLAT_FRAME_RECORD_STRIDE} from '../../../src/splat-analysis/operations/splat-limits';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  decodeCodebookFixtureIndices,
  getExactCodebookFixtureMatch,
  makeCodebookRetrievalFixture,
  rankCodebookScores,
  scoreDecodedCodebookFixture
} from './splat-codebook-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const SCORE_TOLERANCE = 3e-6;

function makeStatus(fixture: Fixture) {
  const complete = fixture.view('uint32', Uint32Array.of(77), 4);
  const inputIncomplete = fixture.view('uint32', Uint32Array.of(77), 8);
  const approximation = fixture.view('uint32', Uint32Array.of(77), 12);
  return {
    views: {
      complete: complete.view,
      inputIncomplete: inputIncomplete.view,
      approximation: approximation.view
    },
    read: async () =>
      (
        await Promise.all([
          readIntegers(complete.buffer, complete.view.byteOffset),
          readIntegers(inputIncomplete.buffer, inputIncomplete.view.byteOffset),
          readIntegers(approximation.buffer, approximation.view.byteOffset)
        ])
      ).flat()
  };
}

function makeQueryOutput(fixture: Fixture, rowCount: number) {
  const scores = fixture.view('float32', new Float32Array(rowCount).fill(-17), 20);
  const validity = fixture.view('uint32', new Uint32Array(rowCount).fill(42), 4);
  const sourceIds = fixture.view('uint32', new Uint32Array(rowCount).fill(42), 16);
  const status = makeStatus(fixture);
  return {
    views: {
      scores: scores.view,
      validity: validity.view,
      sourceIds: sourceIds.view,
      status: status.views
    },
    async check(
      expectedScores: readonly number[],
      expectedIds: Uint32Array,
      expectedStatus: number[]
    ) {
      const [actualScores, actualValidity, actualIds, actualStatus] = await Promise.all([
        readFloats(scores.buffer, scores.view.byteOffset),
        readIntegers(validity.buffer, validity.view.byteOffset),
        readIntegers(sourceIds.buffer, sourceIds.view.byteOffset),
        status.read()
      ]);
      expect(actualScores).toHaveLength(expectedScores.length);
      expectedScores.forEach((expected, row) => {
        if (Number.isNaN(expected)) {
          expect(actualScores[row], `missing scene row ${row}`).toBeNaN();
        } else {
          expect(Number.isFinite(actualScores[row]), `usable scene row ${row}`).toBe(true);
          expect(Math.abs(actualScores[row] - expected)).toBeLessThanOrEqual(SCORE_TOLERANCE);
        }
      });
      expect(actualValidity).toEqual(expectedScores.map(score => Number(Number.isFinite(score))));
      expect(actualIds).toEqual(Array.from(expectedIds));
      expect(actualStatus).toEqual(expectedStatus);
      return actualScores;
    }
  };
}

it('encodes scene rows, matches decoded CPU rankings, and measures exact top-1 recall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = makeCodebookRetrievalFixture();
    const features = fixture.view('float32', reference.features, 12);
    const sourceIds = fixture.view('uint32', reference.sourceIds, 4);
    const query = fixture.view('float32', reference.query, 8);
    const codes = fixture.view('uint32', new Uint32Array(6).fill(0x12345678), 20);
    const codebook = fixture.view('float32', reference.codebook, 16);
    const encodeStatus = makeStatus(fixture);
    const retrieval = makeQueryOutput(fixture, reference.rowCount);
    const shape = {
      rowCount: reference.rowCount,
      featureCount: reference.featureCount,
      codebookCount: reference.codebookCount,
      codebook: codebook.view
    };
    fixture.graph.add(
      new GPUSplatCodebookEncode({
        ...shape,
        features: features.view,
        mask: fixture.view('uint32', reference.mask, 8).view,
        validity: fixture.view('uint32', reference.validity, 12).view,
        weightSum: fixture.view('float32', reference.weightSum, 24).view,
        output: {codes: codes.view, status: encodeStatus.views}
      })
    );
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        ...shape,
        codes: codes.view,
        query: query.view,
        sourceIds: sourceIds.view,
        inputStatus: encodeStatus.views,
        output: retrieval.views
      })
    );
    await fixture.run();
    const packedCodes = await readIntegers(codes.buffer, codes.view.byteOffset);
    expect(packedCodes).toEqual([0, 0x00020001, 0xffff0001, 0xffffffff, 0xffffffff, 0xffff0002]);
    expect(await encodeStatus.read()).toEqual([1, 0, 1]);
    const indices = decodeCodebookFixtureIndices(packedCodes, reference.rowCount);
    const expected = scoreDecodedCodebookFixture(reference, indices, reference.query);
    const actual = await retrieval.check(expected, reference.sourceIds, [1, 0, 1]);
    expect(rankCodebookScores(actual)).toEqual([2, 4, 0, 1, 3, 10]);

    const exactMatches: number[] = [];
    const decodedMatches: number[] = [];
    for (const queryValues of reference.recallQueries) {
      query.buffer.write(queryValues, query.view.byteOffset);
      await fixture.run();
      const decodedScores = scoreDecodedCodebookFixture(reference, indices, queryValues);
      const gpuScores = await retrieval.check(decodedScores, reference.sourceIds, [1, 0, 1]);
      const gpuRank = rankCodebookScores(gpuScores);
      expect(gpuRank).toEqual(rankCodebookScores(decodedScores));
      exactMatches.push(getExactCodebookFixtureMatch(reference, queryValues));
      decodedMatches.push(gpuRank[0]);
    }
    expect(exactMatches).toEqual([1, 3]);
    expect(decodedMatches).toEqual([0, 3]);
    const exactMatchCount = exactMatches.filter(
      (row, index) => row === decodedMatches[index]
    ).length;
    expect(exactMatchCount / exactMatches.length).toBe(0.5);
    expect(packedCodes.length * 4 + reference.codebook.byteLength).toBe(152);

    // When code zero is lost, the duplicate direction at code three still serves those rows.
    const partialCodebook = reference.codebook.slice();
    partialCodebook[0] = Infinity;
    codebook.buffer.write(partialCodebook, codebook.view.byteOffset);
    query.buffer.write(reference.query, query.view.byteOffset);
    await fixture.run();
    expect(await readIntegers(codes.buffer, codes.view.byteOffset)).toEqual([
      0x00030003, 0x00020001, 0xffff0001, 0xffffffff, 0xffffffff, 0xffff0002
    ]);
    expect(await encodeStatus.read()).toEqual([0, 0, 1]);
    await retrieval.check(expected, reference.sourceIds, [0, 1, 1]);

    expect(await readIntegers(features.buffer, features.view.byteOffset)).toEqual(
      Array.from(new Uint32Array(reference.features.buffer))
    );
    expect(await readIntegers(sourceIds.buffer, sourceIds.view.byteOffset)).toEqual(
      Array.from(reference.sourceIds)
    );
  } finally {
    fixture.destroy();
  }
});

it('breaks float32 ties by code order and scores differences in an interior component', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const codebook = fixture.view('float32', Float32Array.of(1, 2 ** -14, 0, 1, 0, 0), 8);
    const feature = fixture.view('float32', Float32Array.of(1, 0, 0), 12);
    const codes = fixture.view('uint32', Uint32Array.of(0x12345678), 4);
    const encodeStatus = makeStatus(fixture);
    const retrieval = makeQueryOutput(fixture, 1);
    const ids = Uint32Array.of(42);
    const shape = {rowCount: 1, featureCount: 3, codebookCount: 2, codebook: codebook.view};
    const losses = {
      candidateOverflow: fixture.view('uint32', Uint32Array.of(0), 4),
      precisionCullCount: fixture.view('uint32', Uint32Array.of(0), 8),
      inputIncomplete: fixture.view('uint32', Uint32Array.of(0), 12),
      approximation: fixture.view('uint32', Uint32Array.of(0), 16)
    };
    fixture.graph.add(
      new GPUSplatCodebookEncode({
        ...shape,
        features: feature.view,
        inputStatus: {
          complete: fixture.view('uint32', Uint32Array.of(1), 20).view,
          candidateOverflow: losses.candidateOverflow.view,
          precisionCullCount: losses.precisionCullCount.view,
          inputIncomplete: losses.inputIncomplete.view,
          approximation: losses.approximation.view
        },
        output: {codes: codes.view, status: encodeStatus.views}
      })
    );
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        ...shape,
        codes: codes.view,
        query: feature.view,
        sourceIds: fixture.view('uint32', ids).view,
        inputStatus: encodeStatus.views,
        output: retrieval.views
      })
    );
    await fixture.run();
    // Both dot products are one and 1 + 2^-28 rounds to one in float32. Code zero wins.
    expect(await readIntegers(codes.buffer, codes.view.byteOffset)).toEqual([0xffff0000]);
    expect(await encodeStatus.read()).toEqual([1, 0, 1]);
    await retrieval.check([1], ids, [1, 0, 1]);

    codebook.buffer.write(Float32Array.of(1, 1, 0, 1, -1, 0), codebook.view.byteOffset);
    feature.buffer.write(Float32Array.of(0, -1, 0), feature.view.byteOffset);
    await fixture.run();
    // The interior component contributes a dot product of -1 for code zero and +1 for code one.
    expect(await readIntegers(codes.buffer, codes.view.byteOffset)).toEqual([0xffff0001]);
    expect(await encodeStatus.read()).toEqual([1, 0, 1]);
    const decodedScore = 1 / Math.sqrt(2);
    await retrieval.check([decodedScore], ids, [1, 0, 1]);

    for (const [name, loss] of Object.entries(losses)) {
      loss.buffer.write(Uint32Array.of(1), loss.view.byteOffset);
      await fixture.run();
      expect(await readIntegers(codes.buffer, codes.view.byteOffset), name).toEqual([0xffff0001]);
      expect(await encodeStatus.read(), name).toEqual([0, 1, 1]);
      await retrieval.check([decodedScore], ids, [0, 1, 1]);
      loss.buffer.write(Uint32Array.of(0), loss.view.byteOffset);
    }
    await fixture.run();
    expect(await encodeStatus.read()).toEqual([1, 0, 1]);
    await retrieval.check([decodedScore], ids, [1, 0, 1]);
  } finally {
    fixture.destroy();
  }
});

it('replays empty-scene status while two unused outputs share a backing word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const sharedEmpty = fixture.view('uint32', new Uint32Array(0), 4);
    sharedEmpty.buffer.write(Uint32Array.of(0xfedcba98), sharedEmpty.view.byteOffset);
    const query = fixture.view('float32', Float32Array.of(1, 0), 8);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        rowCount: 0,
        featureCount: 2,
        codebookCount: 1,
        codebook: fixture.view('float32', Float32Array.of(1, 0)).view,
        codes: fixture.view('uint32', new Uint32Array(0)).view,
        query: query.view,
        sourceIds: fixture.view('uint32', new Uint32Array(0)).view,
        output: {
          scores: fixture.view('float32', new Float32Array(0)).view,
          validity: sharedEmpty.view,
          sourceIds: sharedEmpty.view,
          status: status.views
        }
      })
    );
    await fixture.run();
    expect(await status.read()).toEqual([1, 0, 1]);
    query.buffer.write(Float32Array.of(0, 0), query.view.byteOffset);
    await fixture.run();
    expect(await status.read()).toEqual([0, 0, 1]);
    query.buffer.write(Float32Array.of(1, 0), query.view.byteOffset);
    await fixture.run();
    expect(await status.read()).toEqual([1, 0, 1]);
    expect(await readIntegers(sharedEmpty.buffer, sharedEmpty.view.byteOffset)).toEqual([
      0xfedcba98
    ]);
  } finally {
    fixture.destroy();
  }
});

it('queries resident words independently and rewrites validity and loss on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 3;
    const sourceValues = Uint32Array.of(0xffffffff, 9, 0xf0000000);
    const codebookValues = Float32Array.of(-3e38, 0, 0, 1);
    const codebook = fixture.view('float32', codebookValues, 12);
    const codes = fixture.view('uint32', Uint32Array.of(0x00020001, 0x1234ffff), 4);
    const query = fixture.view('float32', Float32Array.of(3e38, 0), 8);
    const complete = fixture.view('uint32', Uint32Array.of(1), 8);
    const inputIncomplete = fixture.view('uint32', Uint32Array.of(0), 12);
    const approximation = fixture.view('uint32', Uint32Array.of(0), 16);
    const retrieval = makeQueryOutput(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        rowCount,
        featureCount: 2,
        codebookCount: 2,
        codebook: codebook.view,
        codes: codes.view,
        query: query.view,
        sourceIds: fixture.view('uint32', sourceValues, 16).view,
        inputStatus: {
          complete: complete.view,
          inputIncomplete: inputIncomplete.view,
          approximation: approximation.view
        },
        output: retrieval.views
      })
    );
    await fixture.run();
    await retrieval.check([0, NaN, NaN], sourceValues, [0, 0, 0]);

    codes.buffer.write(Uint32Array.of(0x00000001, 0x1234ffff), codes.view.byteOffset);
    await fixture.run();
    await retrieval.check([0, -1, NaN], sourceValues, [1, 0, 0]);

    codebook.buffer.write(Float32Array.of(-3e38, 0, 0, Infinity), codebook.view.byteOffset);
    await fixture.run();
    await retrieval.check([NaN, -1, NaN], sourceValues, [0, 0, 0]);

    codebook.buffer.write(codebookValues, codebook.view.byteOffset);
    query.buffer.write(Float32Array.of(2 ** -149, 0), query.view.byteOffset);
    await fixture.run();
    await retrieval.check([NaN, NaN, NaN], sourceValues, [0, 0, 0]);

    query.buffer.write(Float32Array.of(1, 0), query.view.byteOffset);
    inputIncomplete.buffer.write(Uint32Array.of(1), inputIncomplete.view.byteOffset);
    approximation.buffer.write(Uint32Array.of(1), approximation.view.byteOffset);
    await fixture.run();
    await retrieval.check([0, -1, NaN], sourceValues, [0, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('encodes lifted means with the compositor visibility, validity, and scene order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 3;
    const positions = fixture.view('float32x3', Float32Array.of(1, 0, 3, 0, 0, 1, 0, 0, 2));
    const scales = fixture.view('float32x3', new Float32Array(rowCount * 3).fill(0.2));
    const quaternions = fixture.view(
      'float32',
      Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)
    );
    const rotations = fixture.graph.createDataView(quaternions.view.buffer, {
      format: 'float32x4',
      length: rowCount
    });
    const scene = {
      positions: positions.view,
      scales: scales.view,
      rotations,
      opacities: fixture.view('float32', Float32Array.of(0.75, 0.5, 0.9)).view,
      mask: fixture.view('uint32', Uint32Array.of(1, 1, 0)).view
    };
    const camera = getGPUSplatCameraParameterValues({
      kind: 'orthographic',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      principalPoint: [0.5, 0.5],
      pixelSize: [1, 1],
      near: 0.25,
      far: 10
    });
    const frame = new GPUSplatFrame({
      scene,
      width: 2,
      height: 1,
      tileSize: 1,
      lowPassVariance: 0,
      cameraKind: 'orthographic',
      cameraParameters: fixture.view('float32', camera).view,
      output: {
        records: fixture.view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
          .view,
        tileOffsets: fixture.view('uint32', new Uint32Array(3)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(rowCount * 2)).view,
        status: {
          count: fixture.view('uint32', new Uint32Array(1)).view,
          requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
          overflow: fixture.view('uint32', new Uint32Array(1)).view
        }
      }
    });
    fixture.graph.add(frame);

    const imageComplete = fixture.view('uint32', Uint32Array.of(1));
    const mean = fixture.view('float32', new Float32Array(rowCount * 2), 8);
    const lifted = {
      mean: mean.view,
      weightSum: fixture.view('float32', new Float32Array(rowCount)).view,
      scores: fixture.view('float32', new Float32Array(rowCount)).view,
      labels: fixture.view('uint32', new Uint32Array(rowCount)).view,
      validity: fixture.view('uint32', new Uint32Array(rowCount)).view,
      status: {
        complete: fixture.view('uint32', new Uint32Array(1)).view,
        candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view,
        precisionCullCount: fixture.view('uint32', new Uint32Array(1)).view,
        inputIncomplete: fixture.view('uint32', new Uint32Array(1)).view,
        approximation: fixture.view('uint32', new Uint32Array(1)).view
      }
    };
    fixture.graph.add(
      new GPUSplatFeatureLifting({
        mode: 'feature',
        featureCount: 2,
        minimumAlpha: 0.02,
        views: [
          {
            frame: frame.port,
            values: fixture.view('float32', Float32Array.of(0, 2, 3, 0)).view,
            status: {complete: imageComplete.view}
          }
        ],
        query: fixture.view('float32', Float32Array.of(1, 1)).view,
        output: lifted
      })
    );
    const shape = {
      rowCount,
      featureCount: 2,
      codebookCount: 2,
      codebook: fixture.view('float32', Float32Array.of(1, 0, 0, 1)).view
    };
    const codes = fixture.view('uint32', new Uint32Array(2));
    const encodeStatus = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatCodebookEncode({
        ...shape,
        features: lifted.mean,
        validity: lifted.validity,
        weightSum: lifted.weightSum,
        inputStatus: lifted.status,
        output: {codes: codes.view, status: encodeStatus.views}
      })
    );
    const sourceIds = Uint32Array.of(42, 17, 78);
    const retrieval = makeQueryOutput(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        ...shape,
        codes: codes.view,
        query: fixture.view('float32', Float32Array.of(0, 1)).view,
        sourceIds: fixture.view('uint32', sourceIds).view,
        inputStatus: encodeStatus.views,
        output: retrieval.views
      })
    );
    await fixture.run();
    expect(await readIntegers(codes.buffer)).toEqual([0x00010000, 0xffffffff]);
    await retrieval.check([0, 1, NaN], sourceIds, [1, 0, 1]);

    imageComplete.buffer.write(Uint32Array.of(0));
    await fixture.run();
    expect(await readIntegers(codes.buffer)).toEqual([0xffffffff, 0xffffffff]);
    expect(await encodeStatus.read()).toEqual([0, 1, 1]);
    await retrieval.check([NaN, NaN, NaN], sourceIds, [0, 1, 1]);
  } finally {
    fixture.destroy();
  }
});
