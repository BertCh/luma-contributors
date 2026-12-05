// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  EPIPOLAR_FEATURE_SEARCH_LINE_PARAMETER_LENGTH,
  EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH,
  EPIPOLAR_FEATURE_SEARCH_STATUS,
  GPUEpipolarFeatureSearch,
  getGPUEpipolarFeatureSearchLineParameterValues,
  getGPUEpipolarFeatureSearchParameterValues,
  type GPUEpipolarFeatureSearchProps
} from '../../../src/raster-analysis/epipolar-feature-search/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeEpipolarSearchReference,
  DIAGONAL_FUNDAMENTAL_MATRIX,
  HORIZONTAL_FUNDAMENTAL_MATRIX,
  HORIZONTAL_VIEW_A_TO_B,
  IDENTITY_PINHOLE_RECORD,
  makeNearMatchProblem,
  makeNoisyMatchProblem,
  makePerQueryLineProblem,
  makePlantedEpipolarProblem,
  makeRectifiedBorderProblem,
  makeShortSegmentProblem,
  RECTIFIED_SOURCE_INTRINSICS,
  type ReferenceEpipolarProblem,
  type ReferenceFeatureGrid
} from './epipolar-feature-search-reference';

const COMPONENT_COUNTS = {float32: 1, float32x2: 2, float32x3: 3, float32x4: 4, uint32: 1};
const FLOAT_TOLERANCE = 2e-5;
const SINGLE_PIXEL = {width: 1, height: 1};
const SINGLE_FEATURE: ReferenceFeatureGrid = {
  ...SINGLE_PIXEL,
  patchSize: 1,
  patchEmbeddings: Float32Array.of(1, 0)
};

function makeHarness(
  device: Device,
  initial: ReferenceEpipolarProblem,
  originalImageGrids?: GPUEpipolarFeatureSearchProps['originalImageGrids']
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function port<Format extends keyof typeof COMPONENT_COUNTS>(
    format: Format,
    length: number,
    prefix: number
  ) {
    const buffer = createOutputBuffer(device, prefix + length * COMPONENT_COUNTS[format]);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `epipolar-test-${buffers.length}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {format, length, byteOffset: 4 * prefix}),
      write: (values: Float32Array | Uint32Array) => buffer.write(values, 4 * prefix),
      readFloats: async () => (await readFloat32(buffer)).slice(prefix),
      readWords: async () => (await readUint32(buffer)).slice(prefix)
    };
  }

  function makeGridPorts(grid: ReferenceFeatureGrid) {
    const embeddings = port('float32', grid.patchEmbeddings.length, 3);
    const validity = grid.patchValidity && port('uint32', grid.patchValidity.length, 2);
    return {
      grid: {
        width: grid.width,
        height: grid.height,
        patchSize: grid.patchSize,
        patchEmbeddings: embeddings.view,
        patchValidity: validity?.view
      },
      write: (contents: ReferenceFeatureGrid) => {
        embeddings.write(contents.patchEmbeddings);
        if (validity && contents.patchValidity) validity.write(contents.patchValidity);
      }
    };
  }

  const viewA = makeGridPorts(initial.viewA);
  const viewB = makeGridPorts(initial.viewB);
  const queryPixels = port('float32x2', initial.queryPixels.length, 1);
  const lineSource = initial.epipolarLines && port('float32x3', initial.queryPixels.length, 2);
  const epipolarLines = lineSource && port('float32x3', initial.queryPixels.length, 1);
  const parameters = port(
    'float32',
    lineSource
      ? EPIPOLAR_FEATURE_SEARCH_LINE_PARAMETER_LENGTH
      : EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH,
    3
  );
  const matches = port('float32x4', initial.queryPixels.length, 3);
  const matchStatus = port('uint32', initial.queryPixels.length, 2);
  const approximation = port('uint32', 1, 1);

  return {
    async run(problem: ReferenceEpipolarProblem) {
      viewA.write(problem.viewA);
      viewB.write(problem.viewB);
      parameters.write(problem.parameters);
      if (lineSource && problem.epipolarLines) lineSource.write(problem.epipolarLines);
      if (problem.queryPixels.length > 0) {
        queryPixels.write(Float32Array.from(problem.queryPixels.flat()));
      }
      // Reset only the one-word status. A replay must overwrite earlier successful rows.
      approximation.write(Uint32Array.of(73));
      matches.buffer.write(Float32Array.of(71, 72, 73));
      if (!compiled) {
        if (lineSource && epipolarLines) {
          // Stand-in for an upstream line producer. Only the fixture input is uploaded.
          graph.add(
            createWGSLKernelNode(graph, {
              id: 'publish-test-epipolar-lines',
              operation: 'PublishTestEpipolarLines',
              invocationCount: initial.queryPixels.length,
              bindings: [
                getWGSLKernelBinding('fixtureLines', lineSource.view),
                getWGSLKernelBinding('publishedLines', epipolarLines.view, 'read_write')
              ],
              body: `
let sourceWord = fixtureLinesOffset + 3u * index;
let destinationWord = publishedLinesOffset + 3u * index;
publishedLines[destinationWord] = fixtureLines[sourceWord];
publishedLines[destinationWord + 1u] = fixtureLines[sourceWord + 1u];
publishedLines[destinationWord + 2u] = fixtureLines[sourceWord + 2u];`
            })
          );
        }
        graph.add(
          new GPUEpipolarFeatureSearch({
            viewA: viewA.grid,
            viewB: viewB.grid,
            embeddingWidth: initial.embeddingWidth,
            maximumSteps: initial.maximumSteps,
            minimumRunnerUpSeparation: initial.minimumRunnerUpSeparation,
            queryPixels: queryPixels.view,
            epipolarLines: epipolarLines?.view,
            originalImageGrids,
            parameters: parameters.view,
            output: {
              matches: matches.view,
              matchStatus: matchStatus.view,
              status: {approximation: approximation.view}
            }
          })
        );
        compiled = graph.compile();
      }
      submitGraph(device, compiled);
      const [pixelsAndScores, statuses, approximationWords, prefix] = await Promise.all([
        matches.readFloats(),
        matchStatus.readWords(),
        approximation.readWords(),
        readFloat32(matches.buffer, 3)
      ]);
      expect(prefix).toEqual([71, 72, 73]);
      expect(approximationWords).toEqual([1]);
      return {pixelsAndScores, statuses};
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

async function checkReference(
  harness: ReturnType<typeof makeHarness>,
  problem: ReferenceEpipolarProblem,
  referenceProblem = problem
) {
  const results = await harness.run(problem);
  const expected = computeEpipolarSearchReference(referenceProblem);
  expect(results.statuses).toEqual(
    expected.map(match => EPIPOLAR_FEATURE_SEARCH_STATUS[match.status])
  );
  expect(results.pixelsAndScores).toHaveLength(expected.length * 4);
  expected.forEach((match, queryIndex) => {
    match.result.forEach((value, component) => {
      const actual = results.pixelsAndScores[queryIndex * 4 + component];
      if (Number.isNaN(value)) {
        expect(actual).toBeNaN();
      } else {
        expect(Number.isFinite(actual)).toBe(true);
        expect(Math.abs(actual - value)).toBeLessThanOrEqual(FLOAT_TOLERANCE);
      }
    });
  });
  return results;
}

it('replays calibration, ambiguity and validity through packed subviews without stale output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const calibrated = getGPUEpipolarFeatureSearchParameterValues({
    calibration: {
      intrinsicsA: IDENTITY_PINHOLE_RECORD,
      intrinsicsB: IDENTITY_PINHOLE_RECORD,
      viewAToViewB: HORIZONTAL_VIEW_A_TO_B
    }
  });
  const planted = makePlantedEpipolarProblem(calibrated);
  const harness = makeHarness(device, planted);
  try {
    const found = await checkReference(harness, planted);
    expect(found.pixelsAndScores.slice(0, 2)).toEqual([2, 1.5]);
    expect(found.statuses[2]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature);

    const unmasked = makePlantedEpipolarProblem();
    unmasked.viewA.patchValidity?.set([1], 2);
    const unlocked = await checkReference(harness, unmasked);
    expect(unlocked.statuses[2]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS.found);

    const alternate = makePlantedEpipolarProblem(
      Float32Array.of(...HORIZONTAL_FUNDAMENTAL_MATRIX, 0.1)
    );
    for (const patch of [0, 1, 3, 4]) alternate.viewA.patchEmbeddings.set([1, 1], 2 * patch);
    const ambiguous = await checkReference(harness, alternate);
    const expectedRatio = (1 - 3 / Math.sqrt(10)) / (1 - 1 / Math.sqrt(2));
    expect(ambiguous.statuses[0]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS.ambiguous);
    expect(Math.abs(ambiguous.pixelsAndScores[3] - expectedRatio)).toBeLessThan(FLOAT_TOLERANCE);

    const masked = makePlantedEpipolarProblem();
    masked.viewB.patchValidity?.set([1, 0, 1]);
    masked.viewB.patchEmbeddings.set([0, 0], 4);
    const single = await checkReference(harness, masked);
    expect(single.pixelsAndScores.slice(0, 2)).toEqual([0, 1.5]);
    expect(single.pixelsAndScores[3]).toBeNaN();

    const diagonal = makePlantedEpipolarProblem(
      Float32Array.of(...DIAGONAL_FUNDAMENTAL_MATRIX, 0.8)
    );
    diagonal.queryPixels = [
      [0, 2],
      [0, 2.25],
      [2, 0],
      [1.5, 1.5],
      [4.5, 0.5]
    ];
    const tangency = await checkReference(harness, diagonal);
    expect(tangency.pixelsAndScores[0]).toBeCloseTo(0, 6);
    expect(tangency.pixelsAndScores[1]).toBe(2);
    expect(tangency.pixelsAndScores[3]).toBeNaN();

    const tied = makePlantedEpipolarProblem();
    tied.viewB.patchEmbeddings.set([1, 0, 1, 0, 1, 0]);
    const tie = await checkReference(harness, tied);
    expect(tie.statuses[0]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS.ambiguous);
    expect(tie.pixelsAndScores[0]).toBe(0);
    expect(tie.pixelsAndScores[3]).toBe(1);

    const missing = makePlantedEpipolarProblem();
    missing.viewB.patchEmbeddings.fill(NaN);
    await checkReference(harness, missing);
    await checkReference(harness, {
      ...planted,
      parameters: Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 0, 0.8)
    });
  } finally {
    harness.destroy();
  }
});

it('consumes GPU-written float32x3 subviews and overwrites missing lines on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem = makePerQueryLineProblem();
  const harness = makeHarness(device, problem);
  try {
    const initial = await checkReference(harness, problem);
    expect(initial.statuses).toEqual([
      EPIPOLAR_FEATURE_SEARCH_STATUS.found,
      EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature,
      EPIPOLAR_FEATURE_SEARCH_STATUS.lineOutsideImage,
      EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature,
      EPIPOLAR_FEATURE_SEARCH_STATUS.ambiguous
    ]);
    expect(initial.pixelsAndScores.slice(0, 2)).toEqual([2, 2]);

    const replay = makePerQueryLineProblem();
    replay.epipolarLines?.set([NaN, NaN, NaN, 0, 1, -1.5]);
    replay.parameters = getGPUEpipolarFeatureSearchLineParameterValues(0);
    const replayed = await checkReference(harness, replay);
    expect(replayed.statuses.slice(0, 2)).toEqual([
      EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature,
      EPIPOLAR_FEATURE_SEARCH_STATUS.ambiguous
    ]);
    expect(replayed.pixelsAndScores.slice(0, 4).every(Number.isNaN)).toBe(true);

    const badThreshold = await checkReference(harness, {
      ...problem,
      parameters: Float32Array.of(NaN)
    });
    expect(
      badThreshold.statuses.every(status => status === EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature)
    ).toBe(true);
    expect(badThreshold.pixelsAndScores.every(Number.isNaN)).toBe(true);
  } finally {
    harness.destroy();
  }
});

it.each([1, 2])('keeps an exact match beside a masked %i-pixel source patch', async patchSize => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const firstCentre = (patchSize - 1) * 0.5;
  const problem: ReferenceEpipolarProblem = {
    viewA: {
      width: 2 * patchSize,
      height: patchSize,
      patchSize,
      patchEmbeddings: Float32Array.of(1, 0, 0, 1),
      patchValidity: Uint32Array.of(1, 0)
    },
    viewB: SINGLE_FEATURE,
    embeddingWidth: 2,
    maximumSteps: 2,
    queryPixels: [
      [3, firstCentre],
      [3.125, firstCentre]
    ],
    epipolarLines: Float32Array.of(0, 1, 0, 0, 1, 0),
    parameters: getGPUEpipolarFeatureSearchLineParameterValues()
  };
  const harness = makeHarness(device, problem, {
    viewA: {width: 14, height: patchSize},
    viewB: SINGLE_PIXEL
  });
  try {
    // The first patch centre maps from column 3. Moving by 1/8 of an original pixel
    // adds 1/56 of a patch, so the second query really does sample the masked neighbour.
    const result = await checkReference(harness, problem, {
      ...problem,
      queryPixels: [
        [firstCentre, firstCentre],
        [firstCentre + patchSize / 56, firstCentre]
      ]
    });
    expect(result.statuses).toEqual([
      EPIPOLAR_FEATURE_SEARCH_STATUS.found,
      EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature
    ]);
    expect(result.pixelsAndScores[2]).toBe(1);
  } finally {
    harness.destroy();
  }
});

it('keeps an exact B-line intersection at the sole pixel centre after a 7-to-1 resize', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: ReferenceEpipolarProblem = {
    viewA: SINGLE_FEATURE,
    viewB: SINGLE_FEATURE,
    embeddingWidth: 2,
    maximumSteps: 2,
    queryPixels: [
      [0, 0],
      [0, 0]
    ],
    epipolarLines: Float32Array.of(1, 7, -3, 1, 7, -4),
    parameters: getGPUEpipolarFeatureSearchLineParameterValues()
  };
  const harness = makeHarness(device, problem, {viewA: SINGLE_PIXEL, viewB: {width: 7, height: 1}});
  try {
    // Original column x = 7 * featureColumn + 3. The first line hits and the second misses.
    const result = await checkReference(harness, problem, {
      ...problem,
      epipolarLines: Float32Array.of(7, 7, 0, 7, 7, -1)
    });
    expect(result.statuses).toEqual([
      EPIPOLAR_FEATURE_SEARCH_STATUS.found,
      EPIPOLAR_FEATURE_SEARCH_STATUS.lineOutsideImage
    ]);
    expect(result.pixelsAndScores[2]).toBe(1);
  } finally {
    harness.destroy();
  }
});

it('reports noFeature for a subnormal resized line normal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: ReferenceEpipolarProblem = {
    viewA: SINGLE_FEATURE,
    viewB: {
      width: 1,
      height: 4,
      patchSize: 1,
      patchEmbeddings: Float32Array.of(1, 0, 1, 0, 0, 1, 0, 1)
    },
    embeddingWidth: 2,
    maximumSteps: 2,
    queryPixels: [
      [0, 0],
      [0, 0]
    ],
    epipolarLines: Float32Array.of(0, 1, 0, 0, 2 ** -126, 0),
    parameters: getGPUEpipolarFeatureSearchLineParameterValues()
  };
  const harness = makeHarness(device, problem, {viewA: SINGLE_PIXEL, viewB: {width: 1, height: 2}});
  try {
    // Original row y = 0.5 * featureRow - 0.25. The second row's normal halves below the floor.
    const result = await checkReference(harness, problem, {
      ...problem,
      epipolarLines: Float32Array.of(0, 0.5, -0.25, 0, 2 ** -127, -(2 ** -128))
    });
    expect(result.statuses).toEqual([
      EPIPOLAR_FEATURE_SEARCH_STATUS.found,
      EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature
    ]);
    expect(result.pixelsAndScores[1]).toBeCloseTo(0.5, 6);
  } finally {
    harness.destroy();
  }
});

it('clips a vertical line and bilinearly interpolates both axes in the destination', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = makePlantedEpipolarProblem();
  const problem: ReferenceEpipolarProblem = {
    ...source,
    viewA: {...source.viewA, patchValidity: undefined},
    viewB: {
      width: 6,
      height: 4,
      patchSize: 2,
      patchEmbeddings: Float32Array.of(4, 0, 0, 0, NaN, NaN, 0, 1, 0, 3, NaN, NaN)
    },
    queryPixels: [[1.5, 1.5]],
    maximumSteps: 3,
    parameters: getGPUEpipolarFeatureSearchParameterValues({
      // The line x_B = x_A is unchanged by a large negative rescaling.
      fundamentalMatrix: [0, 0, -(2 ** 600), 0, 0, 0, 2 ** 600, 0, 0]
    })
  };
  for (const patch of [0, 1, 3, 4]) problem.viewA.patchEmbeddings.set([1, 1], 2 * patch);
  const harness = makeHarness(device, problem);
  try {
    const result = await checkReference(harness, problem);
    expect(result.pixelsAndScores.slice(0, 2)).toEqual([1.5, 1.5]);
  } finally {
    harness.destroy();
  }
});

it('includes the calibrated top row and snaps a nearby roundoff miss to that border', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const calibration = {
    intrinsicsA: RECTIFIED_SOURCE_INTRINSICS,
    intrinsicsB: IDENTITY_PINHOLE_RECORD,
    viewAToViewB: HORIZONTAL_VIEW_A_TO_B
  };
  const calibrated = makeRectifiedBorderProblem(
    getGPUEpipolarFeatureSearchParameterValues({calibration})
  );
  // For unit focal lengths, horizontal translation leaves rowA - principalRowA unchanged.
  const expectedRow =
    calibrated.queryPixels[0][1] - calibration.intrinsicsA[3] + calibration.intrinsicsB[3];
  const harness = makeHarness(device, calibrated);
  try {
    const rounded = new Float32Array(calibrated.parameters);
    rounded[8] -= 2 ** -24;
    const roundedLineAtBorder = rounded[7] * calibrated.queryPixels[0][1] + rounded[8];
    expect(roundedLineAtBorder).toBeLessThan(0);
    for (const problem of [calibrated, {...calibrated, parameters: rounded}]) {
      const {pixelsAndScores, statuses} = await checkReference(harness, problem);
      expect(statuses).toEqual([
        EPIPOLAR_FEATURE_SEARCH_STATUS.found,
        EPIPOLAR_FEATURE_SEARCH_STATUS.lineOutsideImage
      ]);
      expect(pixelsAndScores[0]).toBe(1);
      expect(pixelsAndScores[1]).toBeCloseTo(expectedRow, 7);
    }
  } finally {
    harness.destroy();
  }
});

it('chooses an exact descriptor over an earlier near match with the same float32 cosine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem = makeNearMatchProblem();
  const harness = makeHarness(device, problem);
  try {
    const {pixelsAndScores, statuses} = await checkReference(harness, problem);
    expect(statuses[0]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS.found);
    expect(pixelsAndScores[0]).toBe(1);
    expect(pixelsAndScores[2]).toBe(1);
    expect(pixelsAndScores[3]).toBe(0);
  } finally {
    harness.destroy();
  }
});

it('ranks the five distinct float32 corner pixels only once across 128 steps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem = makeShortSegmentProblem();
  const harness = makeHarness(device, problem);
  try {
    const {pixelsAndScores, statuses} = await checkReference(harness, problem);
    expect(statuses[0]).toBe(EPIPOLAR_FEATURE_SEARCH_STATUS.found);
    expect(pixelsAndScores.slice(0, 2)).toEqual([1, 1 - 4 * 2 ** -24]);
    expect(pixelsAndScores[3]).toBeCloseTo(0.25, 5);
  } finally {
    harness.destroy();
  }
});

it('excludes neighbouring bilinear samples from the noisy winner’s ambiguity ratio', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = makeNoisyMatchProblem();
  const cosine = 1 / Math.hypot(1, 0.6);
  const cases = [
    {radius: undefined, status: EPIPOLAR_FEATURE_SEARCH_STATUS.found, ratio: 1 - cosine},
    {
      radius: 0.25,
      status: EPIPOLAR_FEATURE_SEARCH_STATUS.ambiguous,
      ratio: (1 - cosine) / (1 - (cosine * 7) / Math.sqrt(50))
    },
    {radius: 8, status: EPIPOLAR_FEATURE_SEARCH_STATUS.found, ratio: NaN}
  ];
  for (const {radius, status, ratio} of cases) {
    const problem = {...base, minimumRunnerUpSeparation: radius};
    const harness = makeHarness(device, problem);
    try {
      const {pixelsAndScores, statuses} = await checkReference(harness, problem);
      expect(statuses[0]).toBe(status);
      expect(pixelsAndScores[0]).toBeCloseTo(2.5, 5);
      expect(pixelsAndScores[2]).toBeCloseTo(cosine, 5);
      if (Number.isNaN(ratio)) {
        expect(pixelsAndScores[3]).toBeNaN();
      } else {
        expect(pixelsAndScores[3]).toBeCloseTo(ratio, 5);
      }
    } finally {
      harness.destroy();
    }
  }
});

it('visits candidate and channel indices beyond one lane stride for independent queries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const embeddingWidth = 33;
  const source = new Float32Array(2 * embeddingWidth);
  source[0] = 1;
  source[embeddingWidth + 32] = 1;
  const destination = new Float32Array(65 * embeddingWidth);
  destination[33 * embeddingWidth] = 3;
  destination[33 * embeddingWidth + 32] = 4;
  destination[64 * embeddingWidth] = 1;
  const problem: ReferenceEpipolarProblem = {
    viewA: {width: 2, height: 1, patchSize: 1, patchEmbeddings: source},
    viewB: {width: 65, height: 1, patchSize: 1, patchEmbeddings: destination},
    embeddingWidth,
    maximumSteps: 65,
    queryPixels: Array.from({length: 35}, (_, queryIndex) => [queryIndex % 2, 0] as const),
    parameters: Float32Array.of(...HORIZONTAL_FUNDAMENTAL_MATRIX, 0.8)
  };
  const harness = makeHarness(device, problem);
  try {
    const {pixelsAndScores} = await checkReference(harness, problem);
    expect(pixelsAndScores[0]).toBe(64);
    expect(pixelsAndScores[4]).toBe(33);

    destination[33 * embeddingWidth] = -3;
    destination[33 * embeddingWidth + 32] = -4;
    destination[64 * embeddingWidth] = -1;
    const negative = await checkReference(harness, {
      ...problem,
      parameters: Float32Array.of(...HORIZONTAL_FUNDAMENTAL_MATRIX, 0.9)
    });
    expect(negative.pixelsAndScores[0]).toBe(33);
    expect(negative.pixelsAndScores[2]).toBeCloseTo(-0.6, 5);
    expect(negative.pixelsAndScores[3]).toBeCloseTo(0.8, 5);
  } finally {
    harness.destroy();
  }
});
