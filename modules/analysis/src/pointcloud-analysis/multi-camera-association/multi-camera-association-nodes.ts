// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_POSE_RECORD_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUObjectBoxTransform} from '../object-box-transform/index';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../object-boxes-3d/object-box-record';
import type {MultiCameraAssociationPlan} from './gpu-multi-camera-association';
import {
  GPU_MULTI_CAMERA_CALIBRATION_LAYOUT,
  GROUP_FIXED_WORDS,
  GROUP_HEADER_WORDS,
  OBSERVATION_WORDS,
  REPORT_HEADER_WORDS,
  TRACK_STATE_HEADER_WORDS,
  TRACK_STATE_RESIDUAL_WORDS,
  TRACK_STATE_RECORD_WORDS
} from './multi-camera-association-layout';
import {
  ASSOCIATION_DECLARATIONS,
  CAMERA_DECLARATIONS,
  CAMERA_REPROJECTION_DECLARATIONS,
  getCameraValidityWGSL,
  FIT_DECLARATIONS,
  getNormalizeObservationBody,
  OBSERVATION_DECLARATIONS,
  PACK_CAMERA_BODY,
  PAIR_BODY,
  PARAMETER_DECLARATIONS,
  RESOLVE_FRAME_GAP_BODY,
  UNPACK_POSES_BODY
} from './multi-camera-association-kernels';
import {
  getGatherBoxesBody,
  getPublishVisibilityBody,
  getUpdateBody,
  GROUP_BODY,
  GROUP_DECLARATIONS,
  GROUP_MUTATION_DECLARATIONS,
  NEAREST_IMAGE_CELL_WGSL,
  PUBLISH_BOXES_BODY,
  PUBLISH_IDS_BODY,
  PUBLISH_TRACKS_BODY,
  REPORT_DECLARATIONS,
  STATE_DECLARATIONS,
  TRACK_COST_BODY,
  UPDATE_DECLARATIONS
} from './multi-camera-association-tracking-wgsl';
import {GPU_MULTI_CAMERA_PARAMETER_LAYOUT} from './multi-camera-association-parameters';

export function createMultiCameraAssociationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: MultiCameraAssociationPlan
): GPUCommandNode<Parameters>[] {
  const {id, cameras, detectionCount, embeddingDimension, trackCapacity, geometry, output} = plan;
  const cameraCount = cameras.length;
  const groupWords = GROUP_FIXED_WORDS + cameraCount;
  const privateId = `${id}-internal`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = (name: string, words: number) =>
    createContributorTransientView(graph, `${privateId}-${name}`, 'uint32', words);
  const observations = scratch('observations', detectionCount * OBSERVATION_WORDS);
  const features = createContributorTransientView(
    graph,
    `${privateId}-features`,
    'float32',
    Math.max(1, detectionCount * embeddingDimension)
  );
  const groups = scratch('groups', GROUP_HEADER_WORDS + detectionCount * groupWords);
  const report = scratch('report', REPORT_HEADER_WORDS + detectionCount + trackCapacity);
  const cameraPairs = detectionCount * detectionCount;
  const trackPairs = detectionCount * trackCapacity;

  const topology = /* wgsl */ `
const CAMERA_COUNT = ${cameraCount}u;
const CALIBRATION_STRIDE = ${geometry.stride}u;
const DETECTION_COUNT = ${detectionCount}u;
const EMBEDDING_DIMENSION = ${embeddingDimension}u;
const TRACK_CAPACITY = ${trackCapacity}u;
const OBSERVATION_WORDS = ${OBSERVATION_WORDS}u;
const GROUP_WORDS = ${groupWords}u;
const GROUP_HEADER_WORDS = ${GROUP_HEADER_WORDS}u;
const REPORT_HEADER_WORDS = ${REPORT_HEADER_WORDS}u;
const STATE_HEADER_WORDS = ${TRACK_STATE_HEADER_WORDS}u;
const HAS_STATE_RESIDUAL = ${plan.hasStateResidual};
const STATE_WORDS = ${TRACK_STATE_RECORD_WORDS + embeddingDimension + (plan.hasStateResidual ? TRACK_STATE_RESIDUAL_WORDS : 0)}u;
`;
  const settingsInput = binding('settings', plan.parameters);
  const settingsView = plan.frameStamp
    ? scratch('stamped-settings', GPU_MULTI_CAMERA_PARAMETER_LAYOUT.wordCount)
    : plan.parameters;
  const settings = binding('settings', settingsView);
  const calibrationView =
    geometry.kind === 'packed'
      ? geometry.calibration
      : createContributorTransientView(
          graph,
          `${privateId}-calibration`,
          'float32',
          cameraCount * geometry.stride
        );
  const calibration = binding('calibration', calibrationView);
  const cameraValidity = optionalBinding('cameraValidity', plan.cameraValidity);
  const cameraValidityWGSL = getCameraValidityWGSL(
    Boolean(plan.cameraValidity),
    geometry.stride === GPU_MULTI_CAMERA_CALIBRATION_LAYOUT.stride
  );
  const readingCamera =
    PARAMETER_DECLARATIONS + CAMERA_DECLARATIONS + CAMERA_REPROJECTION_DECLARATIONS;
  const readingFit = readingCamera + OBSERVATION_DECLARATIONS + FIT_DECLARATIONS;
  const readingState = GROUP_DECLARATIONS + STATE_DECLARATIONS + REPORT_DECLARATIONS;

  function kernel(
    name: string,
    bindings: WGSLKernelBinding[],
    invocationCount: number,
    declarations: string,
    body: string
  ): void {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${name}`,
        operation: 'Multi-camera association',
        bindings,
        invocationCount,
        declarations: topology + ASSOCIATION_DECLARATIONS + declarations,
        body
      })
    );
  }

  function sortedEdges(name: string, size: number) {
    const keys = scratch(`${name}-keys`, size);
    const rows = scratch(`${name}-rows`, size);
    const sortedKeys = scratch(`${name}-sorted-keys`, size);
    const sortedRows = scratch(`${name}-sorted-rows`, size);
    return {
      keys,
      rows,
      sortedKeys,
      sortedRows,
      sort: new GPUSort({
        id: `${privateId}-${name}-sort`,
        keys,
        values: rows,
        outputKeys: sortedKeys,
        // Small edge tables fit in one stable bitonic dispatch. Larger tables use radix.
        outputValues: sortedRows
      })
    };
  }

  function optionalBinding(name: string, view: GraphDataView | undefined): WGSLKernelBinding[] {
    return view === undefined ? [] : [binding(name, view)];
  }

  if (geometry.kind === 'separate') {
    kernel(
      'pack-camera',
      [
        binding('cameraPoses', geometry.pose),
        binding('pinhole', geometry.intrinsics),
        binding('calibrationOut', calibrationView, 'read_write')
      ],
      cameraCount,
      '',
      PACK_CAMERA_BODY
    );
  }
  if (plan.frameStamp) {
    kernel(
      'resolve-frame-gap',
      [
        settingsInput,
        binding('frameStamp', plan.frameStamp),
        binding('state', plan.trackState, 'read_write'),
        binding('resolvedSettings', settingsView, 'read_write')
      ],
      1,
      PARAMETER_DECLARATIONS,
      RESOLVE_FRAME_GAP_BODY
    );
  }
  nodes.push(
    createFillNode<Parameters>(graph, {
      id: `${id}-clear-features`,
      operation: 'Multi-camera association',
      view: features,
      type: 'f32',
      value: '0.0'
    })
  );
  for (const [cameraIndex, camera] of cameras.entries()) {
    if (camera.count === 0) continue;
    kernel(
      `normalize-${cameraIndex}`,
      [
        settings,
        calibration,
        ...cameraValidity,
        binding('observations', observations, 'read_write'),
        ...optionalBinding('detections', camera.detections),
        ...optionalBinding('boxes', camera.objectBoxes),
        ...optionalBinding('descriptors', camera.embeddings),
        ...(camera.embeddings ? [binding('features', features, 'read_write')] : [])
      ],
      camera.count,
      readingCamera + cameraValidityWGSL,
      getNormalizeObservationBody(
        cameraIndex,
        camera.firstRow,
        camera.width,
        camera.height,
        Boolean(camera.detections),
        Boolean(camera.objectBoxes),
        Boolean(camera.embeddings)
      )
    );
  }

  const spatialEdges = sortedEdges('spatial', cameraPairs);
  kernel(
    'spatial-cost',
    [
      settings,
      calibration,
      binding('observations', observations),
      binding('features', features),
      binding('edgeCosts', spatialEdges.keys, 'read_write'),
      binding('edgeRows', spatialEdges.rows, 'read_write')
    ],
    cameraPairs,
    readingFit,
    PAIR_BODY
  );
  nodes.push(...spatialEdges.sort.getCommandNodes(graph));

  // contract-allow: single-invocation reference-tier greedy union and bearing attachment each scan at most the square of GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT = 64, testing at most GPU_MULTI_CAMERA_MAXIMUM_CAMERA_COUNT = 8 members per group.
  kernel(
    'group',
    [
      settings,
      calibration,
      ...cameraValidity,
      binding('observations', observations),
      binding('edgeCosts', spatialEdges.keys),
      binding('orderedCosts', spatialEdges.sortedKeys),
      binding('orderedRows', spatialEdges.sortedRows),
      binding('groups', groups, 'read_write')
    ],
    1,
    readingFit + cameraValidityWGSL + GROUP_DECLARATIONS + GROUP_MUTATION_DECLARATIONS,
    GROUP_BODY
  );

  const temporalEdges = sortedEdges('temporal', trackPairs);
  kernel(
    'temporal-cost',
    [
      settings,
      calibration,
      binding('observations', observations),
      binding('features', features),
      binding('groups', groups),
      binding('state', plan.trackState),
      binding('trackCosts', temporalEdges.keys, 'read_write'),
      binding('trackEdges', temporalEdges.rows, 'read_write')
    ],
    trackPairs,
    readingCamera + OBSERVATION_DECLARATIONS + GROUP_DECLARATIONS + STATE_DECLARATIONS,
    TRACK_COST_BODY
  );
  nodes.push(...temporalEdges.sort.getCommandNodes(graph));

  // contract-allow: single-invocation reference-tier track update scans sorted edges bounded by GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT = 64 and GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT = 64, and copies only the chosen descriptors.
  kernel(
    'update',
    [
      settings,
      binding('groups', groups),
      binding('state', plan.trackState, 'read_write'),
      binding('features', features),
      binding('orderedCosts', temporalEdges.sortedKeys),
      binding('orderedRows', temporalEdges.sortedRows),
      binding('report', report, 'read_write'),
      ...optionalBinding('sourceComplete', plan.inputComplete)
    ],
    1,
    PARAMETER_DECLARATIONS + readingState + UPDATE_DECLARATIONS,
    getUpdateBody(Boolean(plan.inputComplete))
  );

  kernel(
    'publish-ids',
    [
      binding('groups', groups),
      binding('state', plan.trackState),
      binding('report', report),
      binding('objectIds', output.objectIds, 'read_write'),
      binding('validity', output.validity, 'read_write')
    ],
    detectionCount,
    readingState,
    PUBLISH_IDS_BODY
  );
  kernel(
    'publish-tracks',
    [
      binding('groups', groups),
      binding('state', plan.trackState),
      binding('report', report),
      binding('tracks', output.tracks, 'read_write')
    ],
    trackCapacity,
    readingState,
    PUBLISH_TRACKS_BODY
  );

  for (const [cameraIndex, camera] of cameras.entries()) {
    kernel(
      `publish-visibility-${cameraIndex}`,
      [
        calibration,
        ...cameraValidity,
        binding('groups', groups),
        binding('state', plan.trackState),
        binding('report', report),
        binding('membership', output.membership, 'read_write'),
        binding('visibilityOut', output.visibility, 'read_write'),
        ...optionalBinding('occlusionDepth', camera.occlusionDepth)
      ],
      trackCapacity,
      CAMERA_DECLARATIONS +
        cameraValidityWGSL +
        readingState +
        (camera.occlusionDepth ? NEAREST_IMAGE_CELL_WGSL : ''),
      getPublishVisibilityBody(
        cameraIndex,
        camera.width,
        camera.height,
        Boolean(camera.occlusionDepth)
      )
    );
  }

  if (output.boxes) {
    // Reuse the box transform's canonical yaw and its support-weighted enclosure.
    const poseView =
      geometry.kind === 'separate'
        ? geometry.pose
        : createContributorTransientView(
            graph,
            `${privateId}-poses`,
            'float32',
            cameraCount * GPU_POSE_RECORD_LAYOUT.wordCount
          );
    if (geometry.kind === 'packed') {
      kernel(
        'unpack-poses',
        [calibration, binding('cameraPoses', poseView, 'read_write')],
        cameraCount,
        '',
        UNPACK_POSES_BODY
      );
    }
    const boxWords = detectionCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords;
    const gathered = scratch('gathered-boxes', boxWords);
    const poseIndices = scratch('box-camera-indices', detectionCount);
    for (const [cameraIndex, camera] of cameras.entries()) {
      if (camera.count === 0) continue;
      kernel(
        `gather-boxes-${cameraIndex}`,
        [
          binding('gathered', gathered, 'read_write'),
          binding('poseIndices', poseIndices, 'read_write'),
          binding('groups', groups),
          binding('state', plan.trackState),
          binding('report', report),
          binding('observations', observations),
          ...optionalBinding('sourceBoxes', camera.objectBoxes)
        ],
        camera.count,
        readingState,
        getGatherBoxesBody(cameraIndex, camera.firstRow, camera.objectBoxes !== undefined)
      );
    }
    // The fused prefix drops failed rows. Keep transform-only records so a track with
    // no usable current shape can report the original transform diagnostic.
    const transformedBoxes = scratch('transformed-boxes', boxWords);
    nodes.push(
      ...new GPUObjectBoxTransform({
        id: `${privateId}-box-diagnostics`,
        objectCount: detectionCount,
        boxes: gathered,
        poseIndices,
        sourceToTarget: poseView,
        output: {boxes: transformedBoxes}
      }).getCommandNodes(graph)
    );
    const mergedBoxes = scratch('merged-boxes', boxWords);
    const mergedCount = scratch('merged-box-count', 1);
    nodes.push(
      ...new GPUObjectBoxTransform({
        id: `${privateId}-fuse-boxes`,
        objectCount: detectionCount,
        boxes: gathered,
        poseIndices,
        sourceToTarget: poseView,
        merge: true,
        output: {
          boxes: mergedBoxes,
          sourceRows: scratch('merged-box-source-rows', detectionCount),
          status: {
            count: mergedCount,
            requiredCount: scratch('merged-box-required-count', 1),
            overflow: scratch('merged-box-overflow', 1),
            approximation: scratch('merged-box-approximation', 1)
          }
        }
      }).getCommandNodes(graph)
    );
    kernel(
      'publish-boxes',
      [
        binding('state', plan.trackState),
        binding('mergedBoxes', mergedBoxes),
        binding('mergedCount', mergedCount),
        binding('transformedBoxes', transformedBoxes),
        binding('trackBoxes', output.boxes, 'read_write')
      ],
      trackCapacity,
      STATE_DECLARATIONS,
      PUBLISH_BOXES_BODY
    );
  }

  const statusFields = [
    'count',
    'requiredCount',
    'overflow',
    'invalidCount',
    'unresolvedCount',
    'iterationLimitReached',
    'complete',
    'converged'
  ] as const;
  const statusBlocks = [statusFields.slice(0, 4), statusFields.slice(4)];
  for (const [block, fields] of statusBlocks.entries()) {
    const candidateOverflow = block === 1 ? output.status.candidateOverflow : undefined;
    kernel(
      `publish-status-${block}`,
      [
        binding('report', report),
        ...fields.map(field => binding(field, output.status[field], 'read_write')),
        ...(candidateOverflow
          ? [binding('candidateOverflow', candidateOverflow, 'read_write')]
          : [])
      ],
      1,
      '',
      [
        ...fields.map(
          (field, word) => `${field}[${field}Offset] = report[reportOffset + ${block * 4 + word}u];`
        ),
        ...(candidateOverflow
          ? ['candidateOverflow[candidateOverflowOffset] = report[reportOffset + 8u];']
          : [])
      ].join('\n')
    );
  }
  return nodes;
}
