// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {packGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS,
  GPUCrossViewPointQuery,
  getGPUCrossViewPointQueryParameterValues
} from '../../../src/raster-analysis/cross-view-point-query/index';
import {
  EPIPOLAR_FEATURE_SEARCH_STATUS,
  GPUEpipolarFeatureSearch,
  getGPUEpipolarFeatureSearchLineParameterValues
} from '../../../src/raster-analysis/epipolar-feature-search/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {computeEpipolarSearchReference} from './epipolar-feature-search-reference';

const ORIGINAL_GRID_A = {width: 8, height: 8};
const ORIGINAL_GRID_B = {width: 8, height: 6};
const SOURCE_PIXEL = [5, 3] as const;
const SECOND_SOURCE_PIXEL = [3, 3] as const;
const QUERY_COUNT = 3;
const EMBEDDING_WIDTH = 3;

function descriptorGrid(
  width: number,
  height: number,
  [matchX, matchY]: readonly [number, number]
) {
  // Bilinear sampling reconstructs this affine descriptor exactly. The target pixel is the
  // only position with the source descriptor [1, 0, 0].
  const patchEmbeddings = new Float32Array(width * height * EMBEDDING_WIDTH);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      patchEmbeddings.set(
        [1, column - matchX, row - matchY],
        (row * width + column) * EMBEDDING_WIDTH
      );
    }
  }
  return {width, height, patchSize: 1, patchEmbeddings};
}

it.each([
  {
    title: 'the original grids',
    resized: false,
    source: descriptorGrid(8, 8, SOURCE_PIXEL),
    queryPixelsOnFeatures: [SOURCE_PIXEL, SECOND_SOURCE_PIXEL],
    destination: descriptorGrid(8, 6, [6, 4]),
    expectedPixels: [
      [6, 4],
      [4, 4]
    ],
    referenceLines: [1, -1, -2, 1, -1, 0],
    maximumSteps: 11
  },
  {
    title: 'independently resized grids',
    resized: true,
    source: descriptorGrid(4, 4, [2.25, 1.25]),
    queryPixelsOnFeatures: [
      [2.25, 1.25],
      [1.25, 1.25]
    ] as const,
    destination: descriptorGrid(4, 6, [2.75, 4]),
    expectedPixels: [
      [2.75, 4],
      [1.75, 4]
    ],
    referenceLines: [2, -1, -1.5, 2, -1, 0.5],
    maximumSteps: 10
  }
])('consumes GPU-produced B lines on $title and clears the fallback on invalid calibration', async ({
  resized,
  source,
  queryPixelsOnFeatures,
  destination,
  expectedPixels,
  referenceLines,
  maximumSteps
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {graph, view} = fixture;
    const queryStorage = view(
      'float32',
      Float32Array.of(...SOURCE_PIXEL, ...SECOND_SOURCE_PIXEL, 8, 0)
    );
    const queryPixels = graph.createDataView(queryStorage.view.buffer, {
      format: 'float32x2',
      length: QUERY_COUNT
    });
    const projection = view('float32', new Float32Array(QUERY_COUNT * 2));
    const lines = view('float32x3', new Float32Array(QUERY_COUNT * 3));
    const crossStatus = view('uint32', new Uint32Array(QUERY_COUNT));
    const crossComplete = view('uint32', Uint32Array.of(99));
    const poseValidity = view('uint32', Uint32Array.of(1));
    const intrinsics = {fx: 4, fy: 4, cx: 0, cy: 0};
    const depth = view('float32', new Float32Array(64).fill(NaN));
    // The equal X and Y translations keep x - y at 2 for the first ray and 0 for the second.
    // When B is halved horizontally, substitute x = 2 * resizedX + 0.5 into both lines.
    const pose = packGPUPoseRecord([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0]);
    graph.add(
      new GPUCrossViewPointQuery({
        firstGrid: ORIGINAL_GRID_A,
        secondGrid: ORIGINAL_GRID_B,
        queryPixels,
        firstDepth: {
          id: 'empty-a',
          format: 'float32',
          storage: {kind: 'buffer', values: depth.view}
        },
        viewAToViewB: view('float32', pose).view,
        viewAToViewBValidity: poseValidity.view,
        parameters: view(
          'float32',
          getGPUCrossViewPointQueryParameterValues({
            first: intrinsics,
            second: intrinsics
          })
        ).view,
        output: {
          pixels: graph.createDataView(projection.view.buffer, {
            format: 'float32x2',
            length: QUERY_COUNT
          }),
          rowStatus: crossStatus.view,
          epipolarLines: lines.view,
          status: {
            complete: crossComplete.view,
            approximation: view('uint32', Uint32Array.of(99)).view
          }
        }
      })
    );

    const matches = view('float32', new Float32Array(QUERY_COUNT * 4));
    const statuses = view('uint32', new Uint32Array(QUERY_COUNT));
    const searchApproximation = view('uint32', Uint32Array.of(99));
    const parameters = getGPUEpipolarFeatureSearchLineParameterValues();
    const featureView = (grid: ReturnType<typeof descriptorGrid>) => ({
      ...grid,
      patchEmbeddings: view('float32', grid.patchEmbeddings).view,
      patchValidity: view('uint32', new Uint32Array(grid.width * grid.height).fill(1)).view
    });
    graph.add(
      new GPUEpipolarFeatureSearch({
        viewA: featureView(source),
        viewB: featureView(destination),
        queryPixels,
        epipolarLines: lines.view,
        originalImageGrids: resized ? {viewA: ORIGINAL_GRID_A, viewB: ORIGINAL_GRID_B} : undefined,
        parameters: view('float32', parameters).view,
        embeddingWidth: EMBEDDING_WIDTH,
        maximumSteps,
        output: {
          matches: graph.createDataView(matches.view.buffer, {
            format: 'float32x4',
            length: QUERY_COUNT
          }),
          matchStatus: statuses.view,
          status: {approximation: searchApproximation.view}
        }
      })
    );
    const expected = computeEpipolarSearchReference({
      viewA: source,
      viewB: destination,
      embeddingWidth: EMBEDDING_WIDTH,
      maximumSteps,
      queryPixels: queryPixelsOnFeatures,
      parameters,
      epipolarLines: Float32Array.from(referenceLines)
    });
    for (const [row, match] of expected.entries()) {
      expect(match.status).toBe('found');
      expect(match.result[0]).toBeCloseTo(expectedPixels[row][0], 7);
      expect(match.result[1]).toBeCloseTo(expectedPixels[row][1], 7);
    }

    for (const usable of [1, 0, 1]) {
      poseValidity.buffer.write(Uint32Array.of(usable));
      await fixture.run();
      expect(await readIntegers(crossComplete.buffer)).toEqual([usable]);
      expect(await readIntegers(searchApproximation.buffer)).toEqual([1]);
      const results = await readFloats(matches.buffer);
      const rowStatuses = await readIntegers(crossStatus.buffer);
      const matchStatuses = await readIntegers(statuses.buffer);
      expect(matchStatuses[2]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature);
      expect(results.slice(8).every(Number.isNaN)).toBe(true);
      expect((await readFloats(projection.buffer)).every(Number.isNaN)).toBe(true);
      if (usable === 1) {
        expect(rowStatuses).toEqual([
          GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.unavailable,
          GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.unavailable,
          GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.outsideImage
        ]);
        for (const [row, match] of expected.entries()) {
          expect(matchStatuses[row]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS[match.status]);
          for (const [word, value] of match.result.entries()) {
            expect(results[row * 4 + word]).toBeCloseTo(value, 5);
          }
        }
      } else {
        expect(rowStatuses).toEqual(
          new Array<number>(QUERY_COUNT).fill(GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.invalidInput)
        );
        expect(matchStatuses).toEqual(
          new Array<number>(QUERY_COUNT).fill(EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature)
        );
        expect(results.every(Number.isNaN)).toBe(true);
        expect((await readFloats(lines.buffer)).every(Number.isNaN)).toBe(true);
      }
    }
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('finds the predicted top-row pixel through the rectified line with the next row masked', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {graph, view} = fixture;
    const grid = {width: 2, height: 16};
    const query = view('float32', Float32Array.of(0, 0));
    const queryPixels = graph.createDataView(query.view.buffer, {
      format: 'float32x2',
      length: 1
    });
    const prediction = view('float32', Float32Array.of(99, 99));
    const line = view('float32x3', Float32Array.of(99, 99, 99));
    const rowStatus = view('uint32', Uint32Array.of(99));
    const complete = view('uint32', Uint32Array.of(99));
    const predictionApproximation = view('uint32', Uint32Array.of(99));
    const intrinsics = {fx: 1, fy: 7, cx: 0, cy: 7};
    const mappedIntrinsics = {...intrinsics, fy: 14, cy: 14};
    const parameters = view(
      'float32',
      getGPUCrossViewPointQueryParameterValues({
        first: intrinsics,
        second: intrinsics
      })
    );
    graph.add(
      new GPUCrossViewPointQuery({
        firstGrid: grid,
        secondGrid: grid,
        queryPixels,
        firstDepth: {
          id: 'rectified-a',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: view('float32', new Float32Array(32).fill(1)).view
          }
        },
        parameters: parameters.view,
        viewAToViewB: view('float32', packGPUPoseRecord([1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0])).view,
        output: {
          pixels: graph.createDataView(prediction.view.buffer, {
            format: 'float32x2',
            length: 1
          }),
          epipolarLines: line.view,
          rowStatus: rowStatus.view,
          status: {
            complete: complete.view,
            approximation: predictionApproximation.view
          }
        }
      })
    );
    const embeddingsA = new Float32Array(64);
    embeddingsA.set([1, 0]);
    const embeddingsB = new Float32Array(64);
    embeddingsB.set([0, 1, 1, 0]);
    const maskB = new Uint32Array(32).fill(1);
    maskB.fill(0, 2, 4);
    const matches = view('float32', Float32Array.of(99, 99, 99, 99));
    const matchStatus = view('uint32', Uint32Array.of(99));
    const approximation = view('uint32', Uint32Array.of(99));
    graph.add(
      new GPUEpipolarFeatureSearch({
        viewA: {
          ...grid,
          patchSize: 1,
          patchEmbeddings: view('float32', embeddingsA).view
        },
        viewB: {
          ...grid,
          patchSize: 1,
          patchEmbeddings: view('float32', embeddingsB).view,
          patchValidity: view('uint32', maskB).view
        },
        queryPixels,
        epipolarLines: line.view,
        parameters: view('float32', getGPUEpipolarFeatureSearchLineParameterValues()).view,
        embeddingWidth: 2,
        maximumSteps: 2,
        output: {
          matches: graph.createDataView(matches.view.buffer, {
            format: 'float32x4',
            length: 1
          }),
          matchStatus: matchStatus.view,
          status: {approximation: approximation.view}
        }
      })
    );
    for (const second of [intrinsics, mappedIntrinsics]) {
      parameters.buffer.write(
        getGPUCrossViewPointQueryParameterValues({first: intrinsics, second})
      );
      await fixture.run();
      // (0,-1,1) maps to (1,-1,1). Every point on the source ray has y/z=-1.
      const pixel = await readFloats(prediction.buffer);
      expect(pixel).toEqual([1, 0]);
      const [horizontal, vertical, constant] = await readFloats(line.buffer);
      expect(Math.abs(horizontal * pixel[0] + vertical * pixel[1] + constant)).toBe(0);
      // Unit normalization uses a length and a division, allowed up to eight unit roundoffs.
      expect(Math.abs(Math.abs(vertical) - 1)).toBeLessThanOrEqual(8 * 2 ** -24);
      expect(await readIntegers(rowStatus.buffer)).toEqual([
        GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.predicted
      ]);
      expect(await readIntegers(complete.buffer)).toEqual([1]);
      expect(await readIntegers(predictionApproximation.buffer)).toEqual([1]);
      expect(await readIntegers(approximation.buffer)).toEqual([1]);
      expect(await readIntegers(matchStatus.buffer)).toEqual([
        EPIPOLAR_FEATURE_SEARCH_STATUS.found
      ]);
      const [column, row, cosine, ratio] = await readFloats(matches.buffer);
      expect([column, row, ratio]).toEqual([1, 0, 0]);
      expect(Math.abs(cosine - 1)).toBeLessThanOrEqual(8 * 2 ** -24);
    }
  } finally {
    fixture.destroy();
  }
});
