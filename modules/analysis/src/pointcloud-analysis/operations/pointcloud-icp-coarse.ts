// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  getPointCloudICPCoarseFramesSource,
  getPointCloudICPCoarsePoseSource,
  getPointCloudICPCoarseScoreSource,
  POINT_CLOUD_ICP_COARSE_BASE_CAPACITY,
  POINT_CLOUD_ICP_COARSE_FRAME_POSE_COUNT,
  POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY
} from './pointcloud-icp-coarse-wgsl';
import {getPointCloudKernelNodes} from './pointcloud-kernel-nodes';
import {POINT_CLOUD_ICP_CORRESPONDENCE_WGSL} from './pointcloud-icp-correspondence-wgsl';

// Five wrapper dispatches plus two three-level scalar reductions and their publication nodes.
export const POINT_CLOUD_ICP_COARSE_NODE_ALLOWANCE = 16;

export function getPointCloudICPCoarseLayout(sourceCount: number, targetCount: number) {
  const sourceSampleCount = Math.min(sourceCount, POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY);
  const targetSampleCount = Math.min(targetCount, POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY);
  const baseCount =
    sourceSampleCount >= 4 && targetSampleCount >= 4
      ? Math.min(sourceSampleCount - 3, POINT_CLOUD_ICP_COARSE_BASE_CAPACITY)
      : 0;
  const hypothesisCount =
    POINT_CLOUD_ICP_COARSE_FRAME_POSE_COUNT + baseCount * targetSampleCount ** 4;
  return {sourceSampleCount, targetSampleCount, baseCount, hypothesisCount};
}

type PointCloudICPCoarseProps = {
  id: string;
  source: GraphDataView<'float32x3'>;
  targetPositions: GraphDataView<'float32x3'>;
  initialState: GraphDataView<'float32'>;
  state: GraphDataView<'float32'>;
  parameters?: GraphDataView<'float32'>;
  maximumDistance: string;
  maximumDistanceSquared: string;
  weightExpression: string;
  targetNormals?: GraphDataView<'float32x3'>;
  targetIndex?: {
    sortedIndices: GraphDataView<'uint32'>;
    offsets: GraphDataView<'uint32'>;
  };
};

/** Declares the bounded global candidate search and writes a local initial state for ICP. */
export function getPointCloudICPCoarseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PointCloudICPCoarseProps
): GPUCommandNode<Parameters>[] {
  const {
    id,
    source,
    targetPositions,
    initialState,
    state,
    parameters,
    maximumDistance,
    targetIndex,
    maximumDistanceSquared,
    weightExpression,
    targetNormals
  } = props;
  const {sourceSampleCount, targetSampleCount, baseCount, hypothesisCount} =
    getPointCloudICPCoarseLayout(source.length, targetPositions.length);
  const sourceSamples = createTransientView(
    graph,
    `${id}-source-samples`,
    'float32x3',
    sourceSampleCount
  );
  const targetSamples = createTransientView(
    graph,
    `${id}-target-samples`,
    'float32x3',
    targetSampleCount
  );
  const targetSampleRows = createTransientView(
    graph,
    `${id}-target-sample-rows`,
    'uint32',
    targetSampleCount
  );
  const frames = createTransientView(graph, `${id}-frames`, 'float32x3', 8);
  const scores = createTransientView(graph, `${id}-scores`, 'uint32', hypothesisCount);
  const bestScore = createTransientView(graph, `${id}-best-score`, 'uint32', 1);
  const tiedIndices = createTransientView(graph, `${id}-tied-indices`, 'uint32', hypothesisCount);
  const bestIndex = createTransientView(graph, `${id}-best-index`, 'uint32', 1);
  const nodes = getPointCloudKernelNodes(graph, {
    id: `${id}-sample`,
    length: Math.max(sourceSampleCount, targetSampleCount),
    inputs: {source, targetPositions, ...targetIndex},
    outputs: {sourceSamples, targetSamples, targetSampleRows},
    declarations: /* wgsl */ `
// floor(index * rowCount / sampleCount) without overflow for uint32 row counts.
fn getCoarseSampleRow(index: u32, rowCount: u32, sampleCount: u32) -> u32 {
  return index * (rowCount / sampleCount) + (index * (rowCount % sampleCount)) / sampleCount;
}
`,
    body: /* wgsl */ `
if (index < ${sourceSampleCount}u) {
  let row = getCoarseSampleRow(index, ${source.length}u, ${sourceSampleCount}u);
  writeSourceSamples(index, readSource(row));
}
if (index < ${targetSampleCount}u) {
  let eligibleCount = ${targetIndex ? `readOffsets(${targetIndex.offsets.length - 1}u)` : `${targetPositions.length}u`};
  let sampleCount = min(eligibleCount, ${targetSampleCount}u);
  // The row ID marks padding. Keep the coordinates finite so the shader needs no NaN constant.
  var point = vec3f(0.0);
  var targetRow = 0xffffffffu;
  if (index < sampleCount) {
    let row = getCoarseSampleRow(index, eligibleCount, sampleCount);
    targetRow = ${targetIndex ? 'readSortedIndices(row)' : 'row'};
    point = readTargetPositions(targetRow);
  }
  writeTargetSamples(index, point);
  writeTargetSampleRows(index, targetRow);
}
`
  });
  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-pca`,
      length: 2,
      inputs: {sourceSamples, targetSamples, targetSampleRows},
      outputs: {frames},
      declarations: getPointCloudICPCoarseFramesSource(sourceSampleCount, targetSampleCount),
      body: 'writeCoarseFrame(index);'
    })
  );
  const poseInputs = {
    initialState,
    sourceSamples,
    targetSamples,
    targetSampleRows,
    frames,
    ...(parameters ? {parameters} : {})
  };
  const poseSource = getPointCloudICPCoarsePoseSource(
    sourceSampleCount,
    targetSampleCount,
    baseCount
  );
  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-score`,
      length: hypothesisCount,
      inputs: {...poseInputs, ...(targetNormals ? {targetNormals} : {})},
      outputs: {scores},
      declarations: poseSource + POINT_CLOUD_ICP_CORRESPONDENCE_WGSL,
      body: getPointCloudICPCoarseScoreSource(
        sourceSampleCount,
        targetSampleCount,
        maximumDistance,
        maximumDistanceSquared,
        weightExpression,
        Boolean(targetNormals)
      )
    }),
    ...new GPUReduction({
      id: `${id}-score-minimum`,
      input: scores,
      output: bestScore,
      operation: 'min'
    }).getCommandNodes(graph),
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-select`,
      length: hypothesisCount,
      inputs: {scores, bestScore},
      outputs: {tiedIndices},
      body: 'writeTiedIndices(index, select(0xffffffffu, index, readScores(index) == readBestScore(0u)));'
    }),
    ...new GPUReduction({
      id: `${id}-index-minimum`,
      input: tiedIndices,
      output: bestIndex,
      operation: 'min'
    }).getCommandNodes(graph),
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-initialize`,
      length: 1,
      inputs: {...poseInputs, bestIndex},
      outputs: {state},
      declarations: poseSource,
      body: /* wgsl */ `
for (var entry = 0u; entry < 17u; entry++) { writeState(entry, readInitialState(entry)); }
let hypothesis = readBestIndex(0u);
if (hypothesis == 0u || hypothesis >= ${hypothesisCount}u) { return; }
let pose = getCoarsePose(hypothesis, ${maximumDistance});
if (!pose.valid) { return; }
for (var column = 0u; column < 3u; column++) {
  for (var row = 0u; row < 3u; row++) {
    writeState(column * 4u + row, pose.rotation[column][row]);
  }
  writeState(12u + column, pose.translation[column]);
}
`
    })
  );
  return nodes;
}
