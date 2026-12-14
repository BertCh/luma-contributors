// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {resolveLoopPoseSpatialContext, validateLoopPoseView} from './loop-pose-views';

type UIntView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;
type CompleteStatus = Required<GPUCompletenessStatusPort>;
type LiveCount = Pick<GPUCardinalityPort, 'count'>;

const OPERATION = 'GPULoopPoseCorrespondences';
// Bound each pixel axis where integer centres and half-integer boundaries are exact in float32.
const MAXIMUM_IMAGE_AXIS = 2 ** 23;
// Packed match-order float32x3 output must fit the portable 128 MiB storage-binding limit.
const MAXIMUM_ROW_COUNT = Math.floor(GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE / 12);
const FRAME_STAMP_WORD_COUNT = GPU_FRAME_STAMP_LAYOUT.wordCount;

export type GPULoopPoseCorrespondencesOutput = {
  /** Match-order world XYZ, or NaN for a missing candidate point. */
  worldPoints: GraphDataView<'float32x3'>;
  /** Match-order current-image XY in integer-centre coordinates. */
  currentPixels: GraphDataView<'float32x2'>;
  /** One for a usable XYZ/XY correspondence. Bind as the absolute-pose mask. */
  validity: UIntView;
  /** One when the source certificates, frame identities and candidate camera permit gathering. */
  status: CompleteStatus;
};

export type GPULoopPoseCorrespondencesProps = {
  id?: string;
  /** Local Cartesian world frame in metres. */
  spatialContext?: GPUSpatialContext;
  /** Candidate frame indices, result certificate and the stamp used for the retrieval query. */
  retrieval: {
    ids: GraphDataView<'uint32x2'>;
    frameStamp: UIntView;
    status: LiveCount & CompleteStatus;
  };
  /** One uint32 word holding the selected rank into the live retrieval prefix. */
  parameters: UIntView;
  /** First and second LightGlue feature coordinate columns (two packed scalars per feature). */
  candidateKeypoints: FloatView;
  currentKeypoints: FloatView;
  /** Candidate/current match rows from LightGlue, in that order. */
  matches: {
    leftRows: UIntView;
    rightRows: UIntView;
    /** Two consecutive shared frame stamps, candidate first and then current. */
    frameStamps: UIntView;
    /** Supply complete. LightGlue's certificate includes convergence and the absence of overflow. */
    status: LiveCount & GPUCompletenessStatusPort;
  };
  /** Metric axial depth registered to the rectified candidate feature grid. */
  candidateDepth: {
    width: number;
    height: number;
    depth: FloatView;
    validity: UIntView;
    frameStamp: UIntView;
    intrinsics: FloatView;
    cameraToWorld: FloatView;
    status: CompleteStatus;
  };
  output: GPULoopPoseCorrespondencesOutput;
};

type LoopPoseCorrespondencePlan = Omit<GPULoopPoseCorrespondencesProps, 'matches'> & {
  matches: GPULoopPoseCorrespondencesProps['matches'] & {
    status: LiveCount & CompleteStatus;
  };
};

/**
 * Gathers a bounded, fixed-capacity absolute-pose input directly from resident matches and depth.
 * Candidate keypoints use nearest integer-centre depth lifted on the original subpixel ray.
 * Current keypoints retain subpixel XY.
 * Compile-time: view shapes and candidate image dimensions. Per-frame: all view contents.
 * The caller selects a retrieval row in its live prefix and owns all retained frame data and outputs.
 */
export class GPULoopPoseCorrespondences implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: Readonly<LoopPoseCorrespondencePlan>;
  private readonly graphViews: Readonly<Record<string, GraphDataView>>;

  constructor(input: GPULoopPoseCorrespondencesProps) {
    const props = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'retrieval',
      'parameters',
      'candidateKeypoints',
      'currentKeypoints',
      'matches',
      'candidateDepth',
      'output'
    ]);
    const id = props.id ?? 'loop-pose-correspondences';
    this.id = id;
    const spatialContext = resolveLoopPoseSpatialContext(id, props.spatialContext);
    const {matches, candidateDepth, retrieval, parameters, output} = props;
    validateRequirement(
      id,
      retrieval?.status != null,
      'retrieval must supply ids, the query frameStamp, status.count and status.complete'
    );
    validateRequirement(
      id,
      matches?.status != null,
      'matches must supply rows, frameStamps and matcher status'
    );
    validateRequirement(
      id,
      candidateDepth?.status != null,
      'candidateDepth must supply axial depth, validity, frameStamp, camera records and status.complete'
    );
    validateRequirement(
      id,
      output?.status != null,
      'output must supply worldPoints, currentPixels, validity and status.complete'
    );
    validateWritableStatusFields(id, output.status, ['complete']);

    const {width, height} = candidateDepth;
    validateCapacity(id, 'candidateDepth.width', width, 1, MAXIMUM_IMAGE_AXIS);
    validateCapacity(id, 'candidateDepth.height', height, 1, MAXIMUM_IMAGE_AXIS);
    validateCapacity(id, 'candidateDepth.width * height', width * height, 1, MAXIMUM_ROW_COUNT);

    const {candidateKeypoints, currentKeypoints} = props;
    const {leftRows, rightRows, frameStamps} = matches;
    validateCapacity(id, 'matches.leftRows.length', leftRows?.length ?? 0, 1, MAXIMUM_ROW_COUNT);
    const matchCapacity = leftRows.length;
    validateCapacity(
      id,
      'candidateKeypoints.length / 2',
      (candidateKeypoints?.length ?? 0) / 2,
      1,
      MAXIMUM_ROW_COUNT
    );
    validateCapacity(
      id,
      'currentKeypoints.length / 2',
      (currentKeypoints?.length ?? 0) / 2,
      1,
      MAXIMUM_ROW_COUNT
    );

    const {ids, frameStamp: queryStamp} = retrieval;
    validateCapacity(id, 'retrieval.ids.length', ids?.length ?? 0, 1, MAXIMUM_ROW_COUNT);
    const retrievalStatus = captureConstructionFields(retrieval.status, ['count', 'complete']);
    const matchStatus = captureConstructionFields(matches.status, ['count', 'complete']);
    const matchComplete = matchStatus.complete;
    validateRequirement(
      id,
      matchComplete != null,
      'matches.status.complete must supply a uint32 scalar certificate'
    );
    const depthStatus = captureConstructionFields(candidateDepth.status, ['complete']);
    const outputStatus = captureConstructionFields(output.status, ['complete']);
    const {
      depth,
      validity: depthValidity,
      frameStamp: depthStamp,
      intrinsics,
      cameraToWorld
    } = candidateDepth;
    const {worldPoints, currentPixels, validity} = output;
    const inputs = {
      'retrieval.ids': validateLoopPoseView(id, 'retrieval.ids', ids, 'uint32x2', ids.length),
      'retrieval.status.count': validateLoopPoseView(
        id,
        'retrieval.status.count',
        retrievalStatus.count,
        'uint32',
        1
      ),
      'retrieval.status.complete': validateLoopPoseView(
        id,
        'retrieval.status.complete',
        retrievalStatus.complete,
        'uint32',
        1
      ),
      'retrieval.frameStamp': validateLoopPoseView(
        id,
        'retrieval.frameStamp',
        queryStamp,
        'uint32',
        FRAME_STAMP_WORD_COUNT
      ),
      parameters: validateLoopPoseView(id, 'parameters', parameters, 'uint32', 1),
      candidateKeypoints: validateLoopPoseView(
        id,
        'candidateKeypoints',
        candidateKeypoints,
        'float32',
        candidateKeypoints.length
      ),
      currentKeypoints: validateLoopPoseView(
        id,
        'currentKeypoints',
        currentKeypoints,
        'float32',
        currentKeypoints.length
      ),
      'matches.leftRows': validateLoopPoseView(
        id,
        'matches.leftRows',
        leftRows,
        'uint32',
        matchCapacity
      ),
      'matches.rightRows': validateLoopPoseView(
        id,
        'matches.rightRows',
        rightRows,
        'uint32',
        matchCapacity
      ),
      'matches.frameStamps': validateLoopPoseView(
        id,
        'matches.frameStamps',
        frameStamps,
        'uint32',
        2 * FRAME_STAMP_WORD_COUNT
      ),
      'matches.status.count': validateLoopPoseView(
        id,
        'matches.status.count',
        matchStatus.count,
        'uint32',
        1
      ),
      'matches.status.complete': validateLoopPoseView(
        id,
        'matches.status.complete',
        matchComplete,
        'uint32',
        1
      ),
      'candidateDepth.depth': validateLoopPoseView(
        id,
        'candidateDepth.depth',
        depth,
        'float32',
        width * height
      ),
      'candidateDepth.validity': validateLoopPoseView(
        id,
        'candidateDepth.validity',
        depthValidity,
        'uint32',
        width * height
      ),
      'candidateDepth.frameStamp': validateLoopPoseView(
        id,
        'candidateDepth.frameStamp',
        depthStamp,
        'uint32',
        FRAME_STAMP_WORD_COUNT
      ),
      'candidateDepth.intrinsics': validateLoopPoseView(
        id,
        'candidateDepth.intrinsics',
        intrinsics,
        'float32',
        GPU_PINHOLE_RECORD_LAYOUT.wordCount
      ),
      'candidateDepth.cameraToWorld': validateLoopPoseView(
        id,
        'candidateDepth.cameraToWorld',
        cameraToWorld,
        'float32',
        GPU_POSE_RECORD_LAYOUT.wordCount
      ),
      'candidateDepth.status.complete': validateLoopPoseView(
        id,
        'candidateDepth.status.complete',
        depthStatus.complete,
        'uint32',
        1
      )
    };
    const outputs = {
      'output.worldPoints': validateLoopPoseView(
        id,
        'output.worldPoints',
        worldPoints,
        'float32x3',
        matchCapacity
      ),
      'output.currentPixels': validateLoopPoseView(
        id,
        'output.currentPixels',
        currentPixels,
        'float32x2',
        matchCapacity
      ),
      'output.validity': validateLoopPoseView(
        id,
        'output.validity',
        validity,
        'uint32',
        matchCapacity
      ),
      'output.status.complete': validateLoopPoseView(
        id,
        'output.status.complete',
        outputStatus.complete,
        'uint32',
        1
      )
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.currentPixels': currentPixels, 'output.validity': validity},
      {'output.worldPoints': worldPoints}
    );
    this.graphViews = {...inputs, ...outputs};
    this.props = {
      ...props,
      spatialContext,
      retrieval: {ids, frameStamp: queryStamp, status: retrievalStatus},
      matches: {
        leftRows,
        rightRows,
        frameStamps,
        status: {...matchStatus, complete: matchComplete}
      },
      candidateDepth: {
        width,
        height,
        depth,
        validity: depthValidity,
        frameStamp: depthStamp,
        intrinsics,
        cameraToWorld,
        status: depthStatus
      },
      output: {worldPoints, currentPixels, validity, status: outputStatus}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {
      parameters,
      retrieval,
      candidateKeypoints,
      currentKeypoints,
      matches,
      candidateDepth,
      output
    } = props;
    const {ids, frameStamp: queryStamp, status: retrievalStatus} = retrieval;
    const {leftRows, rightRows, frameStamps, status: matchStatus} = matches;
    const {
      width,
      height,
      depth,
      validity: depthValidity,
      frameStamp: depthStamp,
      intrinsics,
      cameraToWorld
    } = candidateDepth;
    const {worldPoints, currentPixels, validity, status} = output;
    const matchCapacity = leftRows.length;
    validateGraphChunkBindingRanges(graph, id, this.graphViews);

    const binding = getWGSLKernelBinding;
    const matchCount = binding('matchCount', matchStatus.count);
    const ready = binding('ready', status.complete, 'read_write');
    const admittedCount = createContributorTransientView(
      graph,
      `${id}-internal-admitted-count`,
      'uint32',
      1
    );
    const cameraWGSL =
      GPU_CAMERA_GEOMETRY_WGSL +
      getGPUCameraRecordLoadWGSL('intrinsics', 'pinhole') +
      getGPUCameraRecordLoadWGSL('cameraToWorld', 'pose');

    return [
      createWGSLKernelNode(graph, {
        id: `${id}-frame-identity`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          binding('frameIndices', ids),
          binding('retrievalCount', retrievalStatus.count),
          binding('retrievalComplete', retrievalStatus.complete),
          binding('parameters', parameters),
          binding('matchStamps', frameStamps),
          binding('depthStamp', depthStamp),
          binding('queryStamp', queryStamp),
          ready
        ],
        body: /* wgsl */ `
ready[readyOffset] = 0u;
let candidateCount = retrievalCount[retrievalCountOffset];
let candidateRank = parameters[parametersOffset];
if (retrievalComplete[retrievalCompleteOffset] != 1u || candidateRank >= candidateCount ||
    candidateCount > ${ids.length}u) { return; }
let candidate = frameIndicesOffset + 2u * candidateRank;
let low = ${GPU_FRAME_STAMP_LAYOUT.frameIndexLow}u;
let high = ${GPU_FRAME_STAMP_LAYOUT.frameIndexHigh}u;
let matchCandidateLow = matchStamps[matchStampsOffset + low];
let matchCandidateHigh = matchStamps[matchStampsOffset + high];
let matchCurrent = matchStampsOffset + ${FRAME_STAMP_WORD_COUNT}u;
let sameCandidateIndex = matchCandidateLow == frameIndices[candidate] &&
  matchCandidateHigh == frameIndices[candidate + 1u];
let sameCandidate = ${Array.from(
          {length: FRAME_STAMP_WORD_COUNT},
          (_, word) =>
            `matchStamps[matchStampsOffset + ${word}u] == depthStamp[depthStampOffset + ${word}u]`
        ).join(' &&\n  ')};
let sameCurrent = ${Array.from(
          {length: FRAME_STAMP_WORD_COUNT},
          (_, word) =>
            `matchStamps[matchCurrent + ${word}u] == queryStamp[queryStampOffset + ${word}u]`
        ).join(' &&\n  ')};
ready[readyOffset] = select(0u, 1u, sameCandidateIndex && sameCandidate && sameCurrent);`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-source-status`,
        operation: OPERATION,
        // The shared exact rigidity fallback checks 12 Gram entries and 1 determinant for one pose.
        // contract-allow: single-invocation Each exact product or sign check traverses at most 71 words.
        invocationCount: 1,
        bindings: [
          matchCount,
          binding('matchComplete', matchStatus.complete),
          binding('depthComplete', candidateDepth.status.complete),
          binding('intrinsics', intrinsics),
          binding('cameraToWorld', cameraToWorld),
          binding('admittedCount', admittedCount, 'read_write'),
          ready
        ],
        declarations: IS_FINITE_VALUE_WGSL + cameraWGSL + VALID_MATRIX_POSE_BASIS_WGSL,
        body: /* wgsl */ `
let frameAccepted = ready[readyOffset] == 1u;
ready[readyOffset] = 0u;
admittedCount[admittedCountOffset] = 0u;
let count = matchCount[matchCountOffset];
if (!frameAccepted || count > ${matchCapacity}u ||
    matchComplete[matchCompleteOffset] != 1u || depthComplete[depthCompleteOffset] != 1u) { return; }
let pinhole = load_intrinsics(intrinsicsOffset);
${Array.from(
  {length: GPU_PINHOLE_RECORD_LAYOUT.wordCount},
  (_, word) => `if (!isFiniteValue(pinhole[${word}u])) { return; }`
).join('\n')}
if (pinhole[${GPU_PINHOLE_RECORD_LAYOUT.fx}] < 0x1p-126f ||
    pinhole[${GPU_PINHOLE_RECORD_LAYOUT.fy}] < 0x1p-126f) { return; }
let pose = load_cameraToWorld(cameraToWorldOffset);
${Array.from(
  {length: GPU_POSE_RECORD_LAYOUT.wordCount},
  (_, word) => `if (!isFiniteValue(pose[${word}u])) { return; }`
).join('\n')}
if (!poseConvertIsRigid(poseRecordRotation(pose))) { return; }
admittedCount[admittedCountOffset] = count;
ready[readyOffset] = 1u;`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-candidate-points`,
        operation: OPERATION,
        invocationCount: matchCapacity,
        bindings: [
          binding('admittedCount', admittedCount),
          binding('leftRows', leftRows),
          binding('keypoints', candidateKeypoints),
          binding('depth', depth),
          binding('depthValidity', depthValidity),
          binding('intrinsics', intrinsics),
          binding('cameraToWorld', cameraToWorld),
          binding('worldPoints', worldPoints, 'read_write')
        ],
        declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL + cameraWGSL,
        body: /* wgsl */ `
let outputOffset = worldPointsOffset + 3u * index;
worldPoints[outputOffset] = getNaN();
worldPoints[outputOffset + 1u] = getNaN();
worldPoints[outputOffset + 2u] = getNaN();
if (index >= admittedCount[admittedCountOffset]) { return; }
let featureRow = leftRows[leftRowsOffset + index];
if (featureRow >= ${candidateKeypoints.length / 2}u) { return; }
let xy = vec2f(keypoints[keypointsOffset + 2u * featureRow], keypoints[keypointsOffset + 2u * featureRow + 1u]);
if (!isFiniteValue(xy.x) || !isFiniteValue(xy.y) ||
    any(xy < vec2f(-0.5)) || any(xy >= vec2f(${width}.0, ${height}.0) - vec2f(0.5))) { return; }
// Compare with the exact half-pixel boundary. Adding 0.5 first can round across it.
let lower = floor(xy);
let centre = lower + select(vec2f(0.0), vec2f(1.0), xy >= lower + vec2f(0.5));
let pixelRow = u32(centre.x) + ${width}u * u32(centre.y);
if (depthValidity[depthValidityOffset + pixelRow] == 0u) { return; }
let axialDepth = depth[depthOffset + pixelRow];
if (!isFiniteValue(axialDepth) || !(axialDepth > 0.0)) { return; }
let cameraPoint = unprojectPinhole(xy, axialDepth, load_intrinsics(intrinsicsOffset));
let point = applyPoseRecord(load_cameraToWorld(cameraToWorldOffset), cameraPoint);
if (!isFiniteValue(point.x) || !isFiniteValue(point.y) || !isFiniteValue(point.z)) { return; }
worldPoints[outputOffset] = point.x;
worldPoints[outputOffset + 1u] = point.y;
worldPoints[outputOffset + 2u] = point.z;`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-current-pixels`,
        operation: OPERATION,
        invocationCount: matchCapacity,
        bindings: [
          binding('rightRows', rightRows),
          binding('keypoints', currentKeypoints),
          binding('worldPoints', worldPoints),
          binding('currentPixels', currentPixels, 'read_write'),
          binding('rowValidity', validity, 'read_write')
        ],
        declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL,
        body: /* wgsl */ `
let outputOffset = currentPixelsOffset + 2u * index;
currentPixels[outputOffset] = getNaN();
currentPixels[outputOffset + 1u] = getNaN();
rowValidity[rowValidityOffset + index] = 0u;
if (!isFiniteValue(worldPoints[worldPointsOffset + 3u * index])) { return; }
let featureRow = rightRows[rightRowsOffset + index];
if (featureRow >= ${currentKeypoints.length / 2}u) { return; }
let xy = vec2f(keypoints[keypointsOffset + 2u * featureRow], keypoints[keypointsOffset + 2u * featureRow + 1u]);
if (!isFiniteValue(xy.x) || !isFiniteValue(xy.y)) { return; }
currentPixels[outputOffset] = xy.x;
currentPixels[outputOffset + 1u] = xy.y;
rowValidity[rowValidityOffset + index] = 1u;`
      })
    ];
  }
}
