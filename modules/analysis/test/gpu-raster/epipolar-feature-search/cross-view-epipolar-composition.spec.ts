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
