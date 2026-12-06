// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  composePoseRecords,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  MAXIMUM_GPU_POSE_INVERSION_TRANSLATION,
  packGPUPinholeRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {GPUPoseRecordConvert} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {
  GPUAbsolutePoseConsensus,
  getGPUAbsolutePoseConsensusParameterValues
} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/index';
import type {GPUImageFeatureMatchImage} from '../../../src/raster-analysis/image-feature-match/index';
import {resolveLightGlueProps} from '../../../src/raster-analysis/image-feature-match-lightglue/gpu-image-feature-match-lightglue';
import {makeLightGlueCommands} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-nodes';
import {
  ALIKED_DESCRIPTOR_DIMENSIONS,
  getGPUImageFeatureMatchLightGlueParameterValues,
  LIGHTGLUE_ASSIGNMENT_WEIGHTS,
  LIGHTGLUE_DIMENSIONS,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PROJECTION_WEIGHTS
} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters';
import {matchLightGlue} from '../../../src/raster-analysis/image-feature-match-lightglue/lightglue-nodes';
import {
  GPULoopPoseCorrespondences,
  type GPULoopPoseCorrespondencesOutput
} from '../../../src/raster-analysis/place-recognition/gpu-loop-pose-correspondences';
import {
  GPULoopPoseEdge,
  getGPULoopPoseEdgeParameterValues
} from '../../../src/raster-analysis/place-recognition/gpu-loop-pose-edge';
import {
  GPUPlaceRecognition,
  getGPUPlaceRecognitionParameterValues,
  GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT
} from '../../../src/raster-analysis/place-recognition/index';
import {
  GPUPoseGraphOptimization,
  getGPUPoseGraphOptimizationParameterValues,
  POSE_GRAPH_TERMINATION
} from '../../../src/raster-analysis/pose-graph-optimization/index';
import {getGPUVideoFrameStampWords} from '../../../src/raster-analysis/video-frame-tensor/video-frame-replay-source';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {band, outputViews, zeroWeights} from '../image-feature-match-lightglue/lightglue-test-data';
import {
  getLoopCandidateSubpixel,
  getLoopCurrentPixel,
  LOOP_CANDIDATE_FEATURE_ORDER,
  LOOP_CANDIDATE_PIXELS,
  LOOP_CANDIDATE_POINTS,
  LOOP_CURRENT_FEATURE_ORDER,
  LOOP_HYPOTHESIS_COUNT,
  LOOP_IMAGE_SIZE,
  LOOP_IDENTITY_POSE,
  LOOP_MATCH_CAPACITY,
  LOOP_MEASUREMENTS,
  LOOP_SUBPIXEL_SHIFT_METRES,
  LOOP_WORLD_TO_CANDIDATE,
  LOOP_WORLD_TO_CURRENT
} from './loop-pose-composition-fixture';

const OFFSET = 4;
const POSE_WORD_COUNT = GPU_POSE_RECORD_LAYOUT.wordCount;
const FEATURE_COUNT = LOOP_CANDIDATE_POINTS.length;
const MATCH_CAPACITY = LOOP_MATCH_CAPACITY;
const IMAGE = {width: LOOP_IMAGE_SIZE, height: LOOP_IMAGE_SIZE};
const CANDIDATE_FRAME = {frameIndex: 0x100000003n, timestampMicroseconds: -7n};
const SECOND_CANDIDATE_FRAME = {frameIndex: 0x100000004n, timestampMicroseconds: -3n};
const CURRENT_FRAME = {frameIndex: 0x200000003n, timestampMicroseconds: 11n};
const NEXT_FRAME = {frameIndex: 0x300000003n, timestampMicroseconds: 17n};
const DIRECTIONS = ['destinationToSource', 'sourceToDestination'] as const;

function packMatchStamps(candidate: typeof CANDIDATE_FRAME) {
  return Uint32Array.of(
    ...getGPUVideoFrameStampWords(candidate),
    ...getGPUVideoFrameStampWords(CURRENT_FRAME)
  );
}

function makeLoopFixture(device: Device) {
  const fixture = makeSpatialFixture(device);
  const {graph} = fixture;
  const floats = (values: ArrayLike<number>) =>
    fixture.view('float32', Float32Array.from(values), OFFSET);
  const words = (values: ArrayLike<number>) =>
    fixture.view('uint32', Uint32Array.from(values), OFFSET);
  const scalar = () => words([99]);
  const floatOutput = (length: number) => floats(new Float32Array(length).fill(NaN));
  const integerOutput = (length: number) => words(new Uint32Array(length).fill(99));
  const points = (length: number) =>
    fixture.view('float32x3', new Float32Array(length * 3), OFFSET);
  const pairs = <Format extends 'uint32x2' | 'float32x2'>(
    format: Format,
    data: ReturnType<typeof words> | ReturnType<typeof floats>
  ) =>
    graph.createDataView(data.view.buffer, {
      format,
      length: data.view.length / 2,
      byteOffset: OFFSET
    });

  return {fixture, graph, floats, words, scalar, floatOutput, integerOutput, points, pairs};
}

type LoopFixture = ReturnType<typeof makeLoopFixture>;

function addPlaceRecognition(test: LoopFixture) {
  const {graph, floats, words, scalar, floatOutput, pairs} = test;
  const frameStamp = words(getGPUVideoFrameStampWords(CANDIDATE_FRAME));
  const retrievalParameters = words(getGPUPlaceRecognitionParameterValues({}));
  const resultIds = words([0, 0, 0, 0]);
  const retrievalComplete = scalar();
  const retrievalCount = scalar();
  const embeddings = floats([1, 0.25]);
  const output = {
    descriptor: floatOutput(2).view,
    validity: scalar().view,
    ids: pairs('uint32x2', resultIds),
    similarity: floatOutput(2).view,
    status: {
      count: retrievalCount.view,
      requiredCount: scalar().view,
      overflow: scalar().view,
      complete: retrievalComplete.view
    }
  };
  graph.add(
    new GPUPlaceRecognition({
      patchCount: 1,
      embeddingWidth: 2,
      frameStamp: frameStamp.view,
      parameters: retrievalParameters.view,
      patches: {
        patchEmbeddings: embeddings.view,
        patchValidity: words([1]).view,
        status: {complete: words([1]).view}
      },
      database: {
        capacity: 2,
        descriptors: floatOutput(4).view,
        frameIndices: pairs('uint32x2', words([0, 0, 0, 0])),
        state: words(new Uint32Array(GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT)).view
      },
      output
    })
  );
  return {
    frameStamp,
    retrievalParameters,
    output,
    resultIds,
    retrievalComplete,
    retrievalCount,
    embeddings
  };
}

function getCandidateFeatureCoordinates(pixel: (feature: number) => readonly number[]) {
  return Float32Array.from(
    LOOP_CANDIDATE_FEATURE_ORDER.flatMap(feature =>
      feature < FEATURE_COUNT ? [...pixel(feature)] : [5, 3]
    )
  );
}

function getCurrentFeatureCoordinates(pixel: (feature: number) => readonly number[]) {
  return Float32Array.from([
    ...LOOP_CURRENT_FEATURE_ORDER.flatMap(feature => [...pixel(feature)]),
    NaN,
    NaN
  ]);
}

function addPreparedLightGlue(test: LoopFixture) {
  const {fixture, graph, floats, words} = test;
  const weights = zeroWeights(1);
  const projection = LIGHTGLUE_PROJECTION_WEIGHTS.get('input_proj.weight').offset;
  const assignment = LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.final_proj.weight').offset;
  for (let channel = 0; channel < MATCH_CAPACITY; channel++) {
    // GPUMatMul reads K input channels by N output channels, with N contiguous.
    weights.projection[projection + channel * (LIGHTGLUE_DIMENSIONS + 1)] = 1;
    weights.assignment[assignment + channel * (LIGHTGLUE_DIMENSIONS + 1)] = 16;
  }
  weights.layers[0][LIGHTGLUE_LAYER_WEIGHTS[0].get('token_confidence.0.token.0.bias').offset] = 12;
  function featureRows(order: readonly number[], coordinates: Float32Array) {
    const descriptors = new Float32Array(MATCH_CAPACITY * ALIKED_DESCRIPTOR_DIMENSIONS);
    order.forEach((channel, row) => {
      descriptors[row * ALIKED_DESCRIPTOR_DIMENSIONS + channel] = 1;
    });
    return {
      coordinates: floats(coordinates),
      descriptors: floats(descriptors).view,
      validity: words(
        Uint32Array.from({length: MATCH_CAPACITY}, (_, row) => Number(row < order.length))
      ).view,
      invalidCount: words([0]).view
    };
  }
  const candidate = featureRows(
    LOOP_CANDIDATE_FEATURE_ORDER,
    getCandidateFeatureCoordinates(row => LOOP_CANDIDATE_PIXELS[row])
  );
  const current = featureRows(
    LOOP_CURRENT_FEATURE_ORDER,
    getCurrentFeatureCoordinates(row => getLoopCurrentPixel(LOOP_CANDIDATE_POINTS[row]))
  );
  const matchBuffers = new Map<string, Buffer>();
  const output = outputViews((name, format, length) => {
    const port = fixture.view(
      format,
      format === 'float32' ? new Float32Array(length).fill(NaN) : new Uint32Array(length).fill(99),
      OFFSET
    );
    matchBuffers.set(name, port.buffer);
    return port.view;
  }, MATCH_CAPACITY);
  const image: GPUImageFeatureMatchImage = {
    grid: IMAGE,
    bands: [band(floats(new Float32Array(IMAGE.width * IMAGE.height)).view)]
  };
  const thresholds = floats(getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0.1}));
  const plan = resolveLightGlueProps({
    first: image,
    second: image,
    keypointCount: MATCH_CAPACITY,
    maximumIterations: 1,
    weights: {
      aliked: floats(weights.aliked).view,
      projection: floats(weights.projection).view,
      layers: weights.layers.map(layer => floats(layer).view),
      assignment: floats(weights.assignment).view
    },
    parameters: thresholds.view,
    output
  });
  const commands = makeLightGlueCommands(graph, plan.id);
  matchLightGlue(commands, plan, [
    {...candidate, coordinates: candidate.coordinates.view},
    {...current, coordinates: current.coordinates.view}
  ]);
  for (const node of commands.nodes) graph.add(node);
  return {
    candidate,
    current,
    matches: output.matches,
    thresholds,
    readMatchWords: (name: string) => readIntegers(matchBuffers.get(`matches.${name}`)!, OFFSET)
  };
}

function addCandidateDepth(
  test: LoopFixture,
  worldToCandidate: ReturnType<LoopFixture['floats']>['view']
) {
  const {graph, words, floats, scalar, floatOutput} = test;
  const cameraToWorld = floatOutput(POSE_WORD_COUNT).view;
  graph.add(
    new GPUPoseRecordConvert({
      mode: 'invert',
      poseCount: 1,
      records: worldToCandidate,
      output: {records: cameraToWorld, rowStatus: scalar().view}
    })
  );
  const pixelCount = IMAGE.width * IMAGE.height;
  const depth = new Float32Array(pixelCount).fill(NaN);
  LOOP_CANDIDATE_PIXELS.forEach(([column, row], featureRow) => {
    depth[column + row * IMAGE.width] = LOOP_CANDIDATE_POINTS[featureRow][2];
  });
  const complete = words([1]);
  return {
    complete,
    inputs: {
      ...IMAGE,
      depth: floats(depth).view,
      validity: words(Uint32Array.from(depth, value => Number(Number.isFinite(value)))).view,
      cameraToWorld,
      intrinsics: floats(packGPUPinholeRecord({fx: 8, fy: 8, cx: 5, cy: 5})).view,
      status: {complete: complete.view}
    }
  };
}

function addPoseFit(test: LoopFixture, correspondences: GPULoopPoseCorrespondencesOutput) {
  const {graph, words, floatOutput, integerOutput, scalar} = test;
  const transform = floatOutput(POSE_WORD_COUNT + 1);
  const inlierCount = scalar();
  const inliers = integerOutput(MATCH_CAPACITY);
  const output = {
    transform: transform.view,
    inliers: inliers.view,
    inlierCount: inlierCount.view,
    truncatedCost: floatOutput(1).view,
    validity: scalar().view,
    status: {
      iterationCount: scalar().view,
      converged: scalar().view,
      iterationLimitReached: scalar().view
    }
  };
  function packParameters(focalLength: number) {
    return getGPUAbsolutePoseConsensusParameterValues('dlt', {
      camera: {
        focalLengthX: focalLength,
        focalLengthY: focalLength,
        principalPointX: 5,
        principalPointY: 5
      },
      focalScaleRange: [1, 1],
      inlierThreshold: 0.02,
      correspondenceCount: MATCH_CAPACITY
    });
  }
  const parameters = words(packParameters(4));
  graph.add(
    new GPUAbsolutePoseConsensus({
      mode: 'dlt',
      source: correspondences.worldPoints,
      target: correspondences.currentPixels,
      mask: correspondences.validity,
      hypothesisCount: LOOP_HYPOTHESIS_COUNT,
      maximumIterations: 0,
      parameters: parameters.view,
      output
    })
  );
  return {
    output,
    transform,
    inliers,
    inlierCount,
    setFocalLength: (focalLength: number) =>
      parameters.buffer.write(packParameters(focalLength), OFFSET)
  };
}

function addOptimizer(
  test: LoopFixture,
  direction: keyof typeof LOOP_MEASUREMENTS,
  measurement: ReturnType<LoopFixture['floatOutput']>['view']
) {
  const {graph, pairs, words, floats, floatOutput, scalar} = test;
  const objective = floatOutput(1);
  const code = scalar();
  const information = new Float32Array(21);
  for (let row = 0; row < 6; row++) {
    information[(row * (row + 1)) / 2 + row] = 1;
  }
  graph.add(
    new GPUPoseGraphOptimization({
      id: `loop-optimizer-${direction}`,
      nodeCount: 2,
      edgeCount: 1,
      maximumIterations: 0,
      maximumLinearIterations: 1,
      initialWorldToCamera: floats([...LOOP_WORLD_TO_CANDIDATE, ...LOOP_WORLD_TO_CURRENT]).view,
      edgeNodes: pairs('uint32x2', words([0, 1])),
      ...(direction === 'destinationToSource'
        ? {destinationToSource: measurement}
        : {sourceToDestination: measurement}),
      information: floats(information).view,
      rowOffsets: words([0, 1, 2]).view,
      incidences: words([0, 1]).view,
      parameters: floats(getGPUPoseGraphOptimizationParameterValues()).view,
      output: {
        worldToCamera: floatOutput(2 * POSE_WORD_COUNT).view,
        objective: objective.view,
        status: {
          code: code.view,
          validity: scalar().view,
          converged: scalar().view,
          iterationCount: scalar().view,
          iterationLimitReached: scalar().view
        }
      }
    })
  );
  return {objective, code};
}

async function expectPermutedMatches(
  readMatchWords: ReturnType<typeof addPreparedLightGlue>['readMatchWords']
) {
  expect(await readMatchWords('complete')).toEqual([1]);
  expect(await readMatchWords('count')).toEqual([FEATURE_COUNT]);
  const [leftRows, rightRows] = await Promise.all([
    readMatchWords('leftRows'),
    readMatchWords('rightRows')
  ]);
  expect(leftRows.slice(0, FEATURE_COUNT).map((left, row) => [left, rightRows[row]])).toEqual([
    [0, 4],
    [2, 1],
    [3, 3],
    [4, 0],
    [5, 5],
    [6, 2]
  ]);
}

it('composes frame-stamped retrieval, resident LightGlue matches and absolute pose into both loop edge directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Check the prepared fixture with the matcher alone before invoking either pose solver.
  const matcherTest = makeLoopFixture(device);
  try {
    const {readMatchWords} = addPreparedLightGlue(matcherTest);
    await matcherTest.fixture.run();
    await expectPermutedMatches(readMatchWords);
  } finally {
    matcherTest.fixture.destroy();
  }

  const test = makeLoopFixture(device);
  const {fixture, graph, floats, words, scalar, floatOutput, points, pairs, integerOutput} = test;
  try {
    const {
      frameStamp,
      retrievalParameters,
      output: retrieval,
      resultIds,
      retrievalComplete,
      retrievalCount,
      embeddings
    } = addPlaceRecognition(test);
    const {candidate, current, matches, thresholds, readMatchWords} = addPreparedLightGlue(test);
    const worldToCandidate = floats(LOOP_WORLD_TO_CANDIDATE).view;
    const depth = addCandidateDepth(test, worldToCandidate);
    const retainedStamp = words(getGPUVideoFrameStampWords(CANDIDATE_FRAME));
    const matchStamps = words(packMatchStamps(CANDIDATE_FRAME));
    const rank = words([0]);
    const worldPoints = points(MATCH_CAPACITY);
    const currentPixels = floatOutput(MATCH_CAPACITY * 2);
    const validity = integerOutput(MATCH_CAPACITY);
    const complete = scalar();
    const correspondences = {
      worldPoints: worldPoints.view,
      currentPixels: pairs('float32x2', currentPixels),
      validity: validity.view,
      status: {complete: complete.view}
    };
    graph.add(
      new GPULoopPoseCorrespondences({
        retrieval: {...retrieval, frameStamp: frameStamp.view},
        parameters: rank.view,
        candidateKeypoints: candidate.coordinates.view,
        currentKeypoints: current.coordinates.view,
        matches: {...matches, frameStamps: matchStamps.view},
        candidateDepth: {...depth.inputs, frameStamp: retainedStamp.view},
        output: correspondences
      })
    );
    const fit = addPoseFit(test, correspondences);
    const edgeParameters = floats(
      getGPULoopPoseEdgeParameterValues({
        minimumInlierCount: FEATURE_COUNT,
        maximumTruncatedCost: 0.001
      })
    );
    const edges = DIRECTIONS.map(direction => {
      const measurement = floatOutput(POSE_WORD_COUNT);
      const edgeValidity = scalar();
      graph.add(
        new GPULoopPoseEdge({
          id: `edge-${direction}`,
          direction,
          worldToCandidate,
          absolutePose: fit.output,
          parameters: edgeParameters.view,
          output: {measurement: measurement.view, status: {validity: edgeValidity.view}}
        })
      );
      return {
        direction,
        measurement,
        edgeValidity,
        ...addOptimizer(test, direction, measurement.view)
      };
    });

    // Retain two distinct keyframes. The higher cosine match is the first insertion.
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
    frameStamp.buffer.write(getGPUVideoFrameStampWords(SECOND_CANDIDATE_FRAME), OFFSET);
    embeddings.buffer.write(Float32Array.of(0, 1), OFFSET);
    await fixture.run();
    embeddings.buffer.write(Float32Array.of(1, 0.25), OFFSET);
    frameStamp.buffer.write(getGPUVideoFrameStampWords(CURRENT_FRAME), OFFSET);
    retrievalParameters.buffer.write(
      getGPUPlaceRecognitionParameterValues({insertKeyframe: false}),
      OFFSET
    );
    await fixture.run();
    expect(await readIntegers(resultIds.buffer, OFFSET)).toEqual([3, 1, 4, 1]);
    await expectPermutedMatches(readMatchWords);
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual([
      ...new Array<number>(FEATURE_COUNT).fill(1),
      0
    ]);
    const gathered = await readFloats(worldPoints.buffer, OFFSET);
    LOOP_CANDIDATE_POINTS.flat().forEach((expected, word) => {
      expect(gathered[word]).toBeCloseTo(expected, 6);
    });
    expect(gathered.slice(FEATURE_COUNT * 3)).toEqual([NaN, NaN, NaN]);
    const gatheredPixels = await readFloats(currentPixels.buffer, OFFSET);
    LOOP_CANDIDATE_POINTS.flatMap(getLoopCurrentPixel).forEach((expected, word) => {
      expect(gatheredPixels[word]).toBeCloseTo(expected, 5);
    });
    expect(gatheredPixels.slice(FEATURE_COUNT * 2)).toEqual([NaN, NaN]);
    expect(await readIntegers(fit.inlierCount.buffer, OFFSET)).toEqual([FEATURE_COUNT]);
    expect(await readIntegers(fit.inliers.buffer, OFFSET)).toEqual([1, 1, 1, 1, 1, 1, 0]);
    const transform = await readFloats(fit.transform.buffer, OFFSET);
    expect(transform[POSE_WORD_COUNT]).toBeCloseTo(1, 4);
    LOOP_WORLD_TO_CURRENT.forEach((expected, word) =>
      expect(transform[word]).toBeCloseTo(expected, 2)
    );
    for (const edge of edges) {
      const measurement = await readFloats(edge.measurement.buffer, OFFSET);
      LOOP_MEASUREMENTS[edge.direction].forEach((expected, word) =>
        expect(measurement[word]).toBeCloseTo(expected, 2)
      );
      expect(await readIntegers(edge.edgeValidity.buffer, OFFSET)).toEqual([1]);
      expect(await readIntegers(edge.code.buffer, OFFSET)).toEqual([
        POSE_GRAPH_TERMINATION.notConverged
      ]);
      expect((await readFloats(edge.objective.buffer, OFFSET))[0]).toBeLessThan(1e-4);
    }

    // The full stamps stay at the same frame indices. Change one timestamp word at a time.
    retainedStamp.buffer.write(
      getGPUVideoFrameStampWords({
        ...CANDIDATE_FRAME,
        timestampMicroseconds: CANDIDATE_FRAME.timestampMicroseconds + 1n
      }),
      OFFSET
    );
    for (const mismatch of ['candidate', 'current']) {
      if (mismatch === 'current') {
        retainedStamp.buffer.write(getGPUVideoFrameStampWords(CANDIDATE_FRAME), OFFSET);
        matchStamps.buffer.write(
          getGPUVideoFrameStampWords({
            ...CURRENT_FRAME,
            timestampMicroseconds: CURRENT_FRAME.timestampMicroseconds + (1n << 32n)
          }),
          OFFSET + 4 * GPU_FRAME_STAMP_LAYOUT.wordCount
        );
      }
      await fixture.run();
      expect(await readIntegers(complete.buffer, OFFSET), mismatch).toEqual([0]);
      expect(await readIntegers(validity.buffer, OFFSET)).toEqual(
        new Array<number>(MATCH_CAPACITY).fill(0)
      );
      expect(await readFloats(worldPoints.buffer, OFFSET)).toEqual(
        new Array<number>(MATCH_CAPACITY * 3).fill(NaN)
      );
      expect(await readFloats(currentPixels.buffer, OFFSET)).toEqual(
        new Array<number>(MATCH_CAPACITY * 2).fill(NaN)
      );
    }
    matchStamps.buffer.write(packMatchStamps(CANDIDATE_FRAME), OFFSET);
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([1]);
    expect(await readFloats(worldPoints.buffer, OFFSET)).toEqual(gathered);
    expect(await readFloats(currentPixels.buffer, OFFSET)).toEqual(gatheredPixels);

    // Retrieval advances B -> C and still ranks A first, while the certified matches remain A -> B.
    frameStamp.buffer.write(getGPUVideoFrameStampWords(NEXT_FRAME), OFFSET);
    await fixture.run();
    expect(await readIntegers(resultIds.buffer, OFFSET)).toEqual([3, 1, 4, 1]);
    expect(await readIntegers(retrievalComplete.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(depth.complete.buffer, OFFSET)).toEqual([1]);
    await expectPermutedMatches(readMatchWords);
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual(
      new Array<number>(MATCH_CAPACITY).fill(0)
    );
    for (const edge of edges) {
      expect(await readIntegers(edge.edgeValidity.buffer, OFFSET)).toEqual([0]);
    }
    frameStamp.buffer.write(getGPUVideoFrameStampWords(CURRENT_FRAME), OFFSET);

    // A stale depth payload shares the low candidate index word and has a different high word.
    retainedStamp.buffer.write(
      Uint32Array.of(2),
      OFFSET + 4 * GPU_FRAME_STAMP_LAYOUT.frameIndexHigh
    );
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual(
      new Array<number>(MATCH_CAPACITY).fill(0)
    );
    for (const edge of edges) {
      expect(await readIntegers(edge.edgeValidity.buffer, OFFSET)).toEqual([0]);
      expect(await readFloats(edge.measurement.buffer, OFFSET)).toEqual(
        new Array<number>(POSE_WORD_COUNT).fill(NaN)
      );
      expect(await readIntegers(edge.code.buffer, OFFSET)).toEqual([
        POSE_GRAPH_TERMINATION.invalidInput
      ]);
    }

    // Replay the same graph at rank one. Initially its payload still belongs to rank zero.
    retainedStamp.buffer.write(getGPUVideoFrameStampWords(CANDIDATE_FRAME), OFFSET);
    rank.buffer.write(Uint32Array.of(1), OFFSET);
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
    retainedStamp.buffer.write(getGPUVideoFrameStampWords(SECOND_CANDIDATE_FRAME), OFFSET);
    matchStamps.buffer.write(packMatchStamps(SECOND_CANDIDATE_FRAME), OFFSET);
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(fit.inlierCount.buffer, OFFSET)).toEqual([FEATURE_COUNT]);

    // Temporal filtering leaves one live row. Even matching the zero-filled tail cannot
    // admit rank one, which fits the view capacity but lies outside the live prefix.
    const emptyFrame = {frameIndex: 0n, timestampMicroseconds: 0n};
    retrievalParameters.buffer.write(
      getGPUPlaceRecognitionParameterValues({
        insertKeyframe: false,
        recentFrameWindow: 0xffffffff
      }),
      OFFSET
    );
    retainedStamp.buffer.write(getGPUVideoFrameStampWords(emptyFrame), OFFSET);
    matchStamps.buffer.write(packMatchStamps(emptyFrame), OFFSET);
    await fixture.run();
    expect(await readIntegers(retrievalCount.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(resultIds.buffer, OFFSET)).toEqual([3, 1, 0, 0]);
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
    retrievalParameters.buffer.write(
      getGPUPlaceRecognitionParameterValues({insertKeyframe: false}),
      OFFSET
    );
    retainedStamp.buffer.write(getGPUVideoFrameStampWords(SECOND_CANDIDATE_FRAME), OFFSET);
    matchStamps.buffer.write(packMatchStamps(SECOND_CANDIDATE_FRAME), OFFSET);

    rank.buffer.write(Uint32Array.of(2), OFFSET);
    await fixture.run();
    expect(await readIntegers(retrievalCount.buffer, OFFSET)).toEqual([2]);
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
    rank.buffer.write(Uint32Array.of(1), OFFSET);

    // An exhausted matcher can publish rows while withholding the complete certificate.
    thresholds.buffer.write(
      getGPUImageFeatureMatchLightGlueParameterValues({depthConfidence: 1, matchThreshold: 0.1}),
      OFFSET
    );
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([0]);
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual(
      new Array<number>(MATCH_CAPACITY).fill(0)
    );

    // A certified match set still needs to pass the pose-stage admission thresholds.
    thresholds.buffer.write(
      getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0.1}),
      OFFSET
    );
    edgeParameters.buffer.write(
      getGPULoopPoseEdgeParameterValues({
        minimumInlierCount: FEATURE_COUNT + 1,
        maximumTruncatedCost: 0.001
      }),
      OFFSET
    );
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(fit.inlierCount.buffer, OFFSET)).toEqual([FEATURE_COUNT]);
    for (const edge of edges) {
      expect(await readIntegers(edge.edgeValidity.buffer, OFFSET)).toEqual([0]);
      expect(await readFloats(edge.measurement.buffer, OFFSET)).toEqual(
        new Array<number>(POSE_WORD_COUNT).fill(NaN)
      );
    }

    // Identical cameras see the same six noncoplanar subpixel features. Centre-ray snapping
    // would shift world Y by +1 cm relative to these true points and bias the recovered edge.
    edgeParameters.buffer.write(
      getGPULoopPoseEdgeParameterValues({
        minimumInlierCount: FEATURE_COUNT,
        maximumTruncatedCost: 0.001
      }),
      OFFSET
    );
    candidate.coordinates.buffer.write(
      getCandidateFeatureCoordinates(getLoopCandidateSubpixel),
      OFFSET
    );
    current.coordinates.buffer.write(
      getCurrentFeatureCoordinates(getLoopCandidateSubpixel),
      OFFSET
    );
    fit.setFocalLength(8);
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(fit.inlierCount.buffer, OFFSET)).toEqual([FEATURE_COUNT]);
    const subpixelWorld = await readFloats(worldPoints.buffer, OFFSET);
    LOOP_CANDIDATE_POINTS.flatMap(([x, y, z]) => [x, y - LOOP_SUBPIXEL_SHIFT_METRES, z]).forEach(
      (expected, word) => expect(subpixelWorld[word]).toBeCloseTo(expected, 5)
    );
    for (const edge of edges) {
      expect(await readIntegers(edge.edgeValidity.buffer, OFFSET)).toEqual([1]);
      const measurement = await readFloats(edge.measurement.buffer, OFFSET);
      LOOP_IDENTITY_POSE.forEach((expected, word) =>
        expect(measurement[word]).toBeCloseTo(expected, 3)
      );
    }
  } finally {
    fixture.destroy();
  }
}, 90_000);

it('keeps the focal multiplier out of the rigid edge and applies an inclusive reprojection-cost bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {fixture, graph, floats, words, scalar, floatOutput} = makeLoopFixture(device);
  try {
    const cost = floats([0.25]);
    const transform = floats([...LOOP_WORLD_TO_CURRENT, 1]);
    const measurement = floatOutput(POSE_WORD_COUNT);
    const validity = scalar();
    const direction = 'destinationToSource';
    graph.add(
      new GPULoopPoseEdge({
        direction,
        worldToCandidate: floats(LOOP_WORLD_TO_CANDIDATE).view,
        absolutePose: {
          transform: transform.view,
          validity: words([1]).view,
          inlierCount: words([6]).view,
          truncatedCost: cost.view
        },
        parameters: floats(
          getGPULoopPoseEdgeParameterValues({
            minimumInlierCount: 6,
            maximumTruncatedCost: 0.25
          })
        ).view,
        output: {measurement: measurement.view, status: {validity: validity.view}}
      })
    );
    await fixture.run();
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual([1]);
    const matrix = await readFloats(measurement.buffer, OFFSET);

    // Each quarter-turn has two equal nonzero quaternion components. Their common scale
    // cancels in the second normalize. For u = 2^-24, WGSL allows up to 4u relative
    // error for inverseSqrt (2 ULP) and 5u for division (2.5 ULP). The dot contributes
    // < u to the length's relative error. Propagating these through length and the final
    // division gives < 16u relative error per component and < 34u absolute error in the
    // rounded 2*q*q. Allow e = 40u per entry to absorb up to three roundings per term in
    // a three-term dot. Composing two signed permutations then gives 2e + 3e² per entry.
    // The two matrix-vector products for translation obey the same bound times the L1
    // norm of the current translation.
    const rotationEntryError = 40 * 2 ** -24;
    const rotationError = 2 * rotationEntryError + 3 * rotationEntryError ** 2;
    const {rowStride, translationX, translationY, translationZ} = GPU_POSE_RECORD_LAYOUT;
    const translationError =
      rotationError *
      (Math.abs(LOOP_WORLD_TO_CURRENT[translationX]) +
        Math.abs(LOOP_WORLD_TO_CURRENT[translationY]) +
        Math.abs(LOOP_WORLD_TO_CURRENT[translationZ]));
    LOOP_MEASUREMENTS[direction].forEach((expected, word) => {
      const errorBound = word % rowStride === translationX ? translationError : rotationError;
      expect(Math.abs(matrix[word] - expected), `pose word ${word}`).toBeLessThanOrEqual(
        errorBound
      );
    });

    transform.buffer.write(
      Float32Array.of(1.25),
      OFFSET + POSE_WORD_COUNT * Float32Array.BYTES_PER_ELEMENT
    );
    await fixture.run();
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual([1]);
    expect(await readFloats(measurement.buffer, OFFSET)).toEqual(matrix);

    cost.buffer.write(Float32Array.of(0.25 + 2 ** -25), OFFSET);
    await fixture.run();
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual([0]);
    expect(await readFloats(measurement.buffer, OFFSET)).toEqual(
      new Array<number>(POSE_WORD_COUNT).fill(NaN)
    );
  } finally {
    fixture.destroy();
  }
});

it('canonicalizes near-rigid edge inputs and refuses measurements outside the shared inverse limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {fixture, graph, floats, words, scalar, floatOutput} = makeLoopFixture(device);
  try {
    const worldToCandidate = floats([1 + 2 ** -12, 0, 0, 100, 0, 1, 0, 0, 0, 0, 1, 0]);
    const worldToCurrent = floats([1, 0, 0, 100, 0, 1, 0, 0, 0, 0, 1, 0, 1]);
    const absolutePose = {
      transform: worldToCurrent.view,
      validity: words([1]).view,
      inlierCount: words([6]).view,
      truncatedCost: floats([0]).view
    };
    const parameters = floats(
      getGPULoopPoseEdgeParameterValues({
        minimumInlierCount: 6,
        maximumTruncatedCost: 0
      })
    ).view;
    const outputs = DIRECTIONS.map(direction => {
      const measurement = floatOutput(POSE_WORD_COUNT);
      const validity = scalar();
      graph.add(
        new GPULoopPoseEdge({
          id: `inverse-check-${direction}`,
          direction,
          worldToCandidate: worldToCandidate.view,
          absolutePose,
          parameters,
          output: {measurement: measurement.view, status: {validity: validity.view}}
        })
      );
      return {measurement, validity};
    });
    await fixture.run();
    const [canonical, reverse] = await Promise.all(
      outputs.map(async ({measurement, validity}) => {
        expect(await readIntegers(validity.buffer, OFFSET)).toEqual([1]);
        const pose = await readFloats(measurement.buffer, OFFSET);
        LOOP_IDENTITY_POSE.forEach((expected, word) => expect(pose[word]).toBeCloseTo(expected, 6));
        return pose;
      })
    );
    for (const product of [
      composePoseRecords(canonical, reverse),
      composePoseRecords(reverse, canonical)
    ]) {
      LOOP_IDENTITY_POSE.forEach((expected, word) =>
        expect(product[word]).toBeCloseTo(expected, 6)
      );
    }

    const sameCamera = Float32Array.of(0, -1, 0, 65536, 1, 0, 0, 0, 0, 0, 1, 0);
    worldToCandidate.buffer.write(sameCamera, OFFSET);
    worldToCurrent.buffer.write(Float32Array.of(...sameCamera, 1), OFFSET);
    await fixture.run();
    for (const {measurement, validity} of outputs) {
      expect(await readIntegers(validity.buffer, OFFSET)).toEqual([1]);
      const pose = await readFloats(measurement.buffer, OFFSET);
      // Identical input transforms cancel exactly. Six float32 unit roundoffs allow
      // for the three products and the quaternion conversion of a rotation word.
      LOOP_IDENTITY_POSE.forEach((expected, word) => {
        if (word % 4 === 3) expect(Math.abs(pose[word])).toBe(0);
        else expect(Math.abs(pose[word] - expected)).toBeLessThanOrEqual(6 * 2 ** -24);
      });
    }

    for (const origin of [65536, 2 ** 22]) {
      const rotation = [0, -1, 0, origin, 1, 0, 0, 0, 0, 0, 1, 0];
      worldToCurrent.buffer.write(Float32Array.of(...rotation, 1), OFFSET);
      rotation[3] = origin + 1;
      worldToCandidate.buffer.write(Float32Array.from(rotation), OFFSET);
      await fixture.run();
      for (const [index, {measurement, validity}] of outputs.entries()) {
        const pose = await readFloats(measurement.buffer, OFFSET);
        expect(await readIntegers(validity.buffer, OFFSET)).toEqual([1]);
        // The identical bases cancel exactly, and Sterbenz subtraction gives ±1.
        LOOP_IDENTITY_POSE.forEach((value, word) =>
          expect(pose[word] + 0).toBe(word === 3 ? (index === 0 ? 1 : -1) : value)
        );
      }
    }

    const random = createSeededRandom(0xecde51);
    for (let iteration = 0; iteration < 20; iteration++) {
      const [candidateX, candidateY, candidateZ, currentX, currentY, currentZ] = Array.from(
        {length: 6},
        () => Math.fround(4 * random() - 2)
      );
      worldToCandidate.buffer.write(
        Float32Array.of(0, -1, 0, candidateX, 1, 0, 0, candidateY, 0, 0, 1, candidateZ),
        OFFSET
      );
      worldToCurrent.buffer.write(
        Float32Array.of(1, 0, 0, currentX, 0, 1, 0, currentY, 0, 0, 1, currentZ, 1),
        OFFSET
      );
      // Current (x,y,z) maps to world by subtracting the current translation.
      // Turning that world point by +90° about Z maps (X,Y,Z) to (-Y,X,Z).
      // For the reverse direction, subtract the candidate translation first,
      // turn by -90° to reach world, then add the current translation.
      const expected = [
        [
          0,
          -1,
          0,
          candidateX + currentY,
          1,
          0,
          0,
          candidateY - currentX,
          0,
          0,
          1,
          candidateZ - currentZ
        ],
        [
          0,
          1,
          0,
          currentX - candidateY,
          -1,
          0,
          0,
          currentY + candidateX,
          0,
          0,
          1,
          currentZ - candidateZ
        ]
      ];
      await fixture.run();
      for (const [index, {measurement, validity}] of outputs.entries()) {
        expect(await readIntegers(validity.buffer, OFFSET)).toEqual([1]);
        const pose = await readFloats(measurement.buffer, OFFSET);
        // Normalization and quaternion products can perturb zeros in R. Allow 32
        // float32 roundoffs times 4, the supremum of the fitted translation difference.
        expected[index].forEach((value, word) =>
          expect(
            Math.abs(pose[word] - value),
            `iteration ${iteration}, ${DIRECTIONS[index]}, pose word ${word}`
          ).toBeLessThanOrEqual(32 * 4 * 2 ** -24)
        );
      }
    }

    const diagonal = Math.SQRT1_2;
    const limit = MAXIMUM_GPU_POSE_INVERSION_TRANSLATION;
    worldToCandidate.buffer.write(
      Float32Array.of(diagonal, -diagonal, 0, 0, diagonal, diagonal, 0, 0, 0, 0, 1, 0),
      OFFSET
    );
    worldToCurrent.buffer.write(
      Float32Array.of(1, 0, 0, limit, 0, 1, 0, limit, 0, 0, 1, 0, 1),
      OFFSET
    );
    await fixture.run();
    for (const {measurement, validity} of outputs) {
      expect(await readIntegers(validity.buffer, OFFSET)).toEqual([0]);
      expect(await readFloats(measurement.buffer, OFFSET)).toEqual(
        new Array<number>(POSE_WORD_COUNT).fill(NaN)
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('gathers seeded subpixel rays at capacity and clears replay outputs on overflow or empty input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {fixture, graph, floats, words, scalar, points, pairs, floatOutput, integerOutput} =
    makeLoopFixture(device);
  try {
    const capacity = 24;
    const width = 8;
    const height = 4;
    const random = createSeededRandom(0x53a914);
    const depthSamples = Float32Array.from({length: width * height}, () => 0.25 + 4 * random());
    const sourceRows = Array.from(
      {length: capacity},
      (_, index) => (7 * index + 1) % (width * height)
    );
    const source = sourceRows.map((row, index) => [
      Math.fround((row % width) + (index === 0 ? -0.5 : 0.4 * random() - 0.2)),
      Math.fround(Math.floor(row / width) + 0.4 * random() - 0.2)
    ]);
    const target = source.map(([x, y]) => [Math.fround(7.375 - x), Math.fround(y + 0.625)]);
    const order = Array.from({length: capacity}, (_, index) => (5 * index) % capacity);
    const depth = floats(depthSamples);
    const sourceValidity = words(new Uint32Array(width * height).fill(1));
    const live = words([capacity]);
    const leftRows = words(order);
    const rightRows = words(order.map(index => capacity - 1 - index));
    const worldPoints = points(capacity);
    const currentPixels = floatOutput(capacity * 2);
    const validity = integerOutput(capacity);
    const complete = scalar();
    graph.add(
      new GPULoopPoseCorrespondences({
        retrieval: {
          ids: pairs('uint32x2', words([3, 1])),
          frameStamp: words(getGPUVideoFrameStampWords(CURRENT_FRAME)).view,
          status: {count: words([1]).view, complete: words([1]).view}
        },
        parameters: words([0]).view,
        candidateKeypoints: floats(source.flat()).view,
        currentKeypoints: floats(target.flat()).view,
        matches: {
          leftRows: leftRows.view,
          rightRows: rightRows.view,
          frameStamps: words(packMatchStamps(CANDIDATE_FRAME)).view,
          status: {count: live.view, complete: words([1]).view}
        },
        candidateDepth: {
          width,
          height,
          depth: depth.view,
          validity: sourceValidity.view,
          frameStamp: words(getGPUVideoFrameStampWords(CANDIDATE_FRAME)).view,
          intrinsics: floats([2.5, 4.25, 2.125, 1.25]).view,
          cameraToWorld: floats([0, 0, 1, 4, 0, 1, 0, -3, -1, 0, 0, 2]).view,
          status: {complete: words([1]).view}
        },
        output: {
          worldPoints: worldPoints.view,
          currentPixels: pairs('float32x2', currentPixels),
          validity: validity.view,
          status: {complete: complete.view}
        }
      })
    );
    await fixture.run();
    const [xyz, pixels] = await Promise.all([
      readFloats(worldPoints.buffer, OFFSET),
      readFloats(currentPixels.buffer, OFFSET)
    ]);
    const expected = order.flatMap(index => {
      const [x, y] = source[index];
      const axial = depthSamples[sourceRows[index]];
      // Closed form of the above signed permutation, evaluated without packed calibration.
      return [axial + 4, ((y - 1.25) * axial) / 4.25 - 3, 2 - ((x - 2.125) * axial) / 2.5];
    });
    // A unit-axis transform has no rotational dot cancellation. Ten float32
    // roundoffs bounded by 12 m cover the lift, principal subtraction and translation.
    expected.forEach((value, word) =>
      expect(Math.abs(xyz[word] - value)).toBeLessThanOrEqual(10 * 12 * 2 ** -24)
    );
    expect(pixels).toEqual(order.flatMap(index => target[capacity - 1 - index]));
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual(
      new Array<number>(capacity).fill(1)
    );
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([1]);
    await fixture.run();
    expect(await readFloats(worldPoints.buffer, OFFSET)).toEqual(xyz);
    expect(await readFloats(currentPixels.buffer, OFFSET)).toEqual(pixels);

    const invalidDepth = depthSamples.slice();
    [NaN, Infinity, 0, -1].forEach((value, index) => {
      invalidDepth[sourceRows[order[index]]] = value;
    });
    depth.buffer.write(invalidDepth, OFFSET);
    const mask = new Uint32Array(width * height).fill(1);
    mask[sourceRows[order[4]]] = 0;
    sourceValidity.buffer.write(mask, OFFSET);
    leftRows.buffer.write(Uint32Array.of(0xffffffff), OFFSET + 5 * 4);
    await fixture.run();
    expect(await readIntegers(complete.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(validity.buffer, OFFSET)).toEqual([
      ...new Array<number>(6).fill(0),
      ...new Array<number>(capacity - 6).fill(1)
    ]);
    expect(await readFloats(worldPoints.buffer, OFFSET)).toEqual([
      ...new Array<number>(18).fill(NaN),
      ...xyz.slice(18)
    ]);
    expect(await readFloats(currentPixels.buffer, OFFSET)).toEqual([
      ...new Array<number>(12).fill(NaN),
      ...pixels.slice(12)
    ]);

    for (const count of [capacity + 1, 0]) {
      live.buffer.write(Uint32Array.of(count), OFFSET);
      await fixture.run();
      expect(await readIntegers(complete.buffer, OFFSET)).toEqual([Number(count === 0)]);
      expect(await readIntegers(validity.buffer, OFFSET)).toEqual(
        new Array<number>(capacity).fill(0)
      );
      expect(await readFloats(worldPoints.buffer, OFFSET)).toEqual(
        new Array<number>(capacity * 3).fill(NaN)
      );
      expect(await readFloats(currentPixels.buffer, OFFSET)).toEqual(
        new Array<number>(capacity * 2).fill(NaN)
      );
    }
  } finally {
    fixture.destroy();
  }
});
