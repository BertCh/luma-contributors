// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_QUATERNION_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURigExtrinsicCalibration} from './gpu-rig-extrinsic-calibration';
import {
  RIG_EDGE_CODES_WGSL,
  RIG_EDGE_WORDS,
  RIG_FINITE_WGSL,
  RIG_HYPOTHESIS_WORDS,
  RIG_PARAMETERS_WGSL
} from './rig-extrinsic-calibration-parameters';
import {
  getGatherRigMatchesBody,
  getRigResolveBody,
  RIG_COMPACT_MATCHES_BODY,
  RIG_DEPTH_SCALE_WGSL,
  RIG_ESSENTIAL_WGSL,
  RIG_HYPOTHESIS_WGSL,
  RIG_INTRINSICS_WGSL,
  RIG_MATCH_WORDS,
  RIG_REFIT_WGSL,
  RIG_SAMPLE_BODY
} from './rig-essential-wgsl';
import {
  getTargetPoseWGSL,
  RIG_POSE_WGSL,
  RIG_TARGET_BODY,
  WRITE_RIG_EDGE_WGSL
} from './rig-pose-wgsl';
import {
  getRigGraphWGSL,
  getRigRefinementWGSL,
  getSeedRigBody,
  READ_RIG_POSE_WGSL,
  RIG_CONTROL_WGSL,
  RIG_CONTROL_WORDS,
  RIG_PUBLISH_CAMERAS_BODY,
  RIG_PUBLISH_STATUS_BODY,
  RIG_REFINE_BODY,
  WRITE_RIG_POSE_WGSL
} from './rig-refinement-wgsl';

const OPERATION = 'GPURigExtrinsicCalibration';
const EDGE_INDEX_WGSL = 'override EDGE_INDEX: u32;';
const ENDPOINTS_WGSL = 'override LEFT_CAMERA: u32; override RIGHT_CAMERA: u32;';
const RIG_EDGE_POSE_WGSL = RIG_POSE_WGSL + RIG_EDGE_CODES_WGSL;
const RIG_MATCH_POSE_WGSL =
  RIG_EDGE_POSE_WGSL + RIG_PARAMETERS_WGSL + RIG_INTRINSICS_WGSL + RIG_ESSENTIAL_WGSL;

function read(name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export function getRigCalibrationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURigExtrinsicCalibration['props']
): readonly GPUCommandNode<Parameters>[] {
  const {cameraCount, observations, output, maximumIterations, hypothesisCount, intrinsics} = props;
  const edgeCount = observations.length;
  const maximumMatchCapacity = observations.reduce(
    (maximum, observation) =>
      observation.kind === 'matches'
        ? Math.max(maximum, observation.matches.leftRows.length)
        : maximum,
    0
  );
  const requiredBindings = maximumMatchCapacity > 0 ? 8 : 7;
  validateRequirement(
    id,
    graph.device.limits.maxStorageBuffersPerShaderStage >= requiredBindings,
    `device.limits.maxStorageBuffersPerShaderStage must be at least ${requiredBindings}`
  );
  for (const [name, words] of [
    ['edges', RIG_EDGE_WORDS * edgeCount],
    ['retained', GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount * cameraCount],
    ['control', RIG_CONTROL_WORDS],
    ['dispatch', 3],
    ['match header', 2],
    ['matches', RIG_MATCH_WORDS * maximumMatchCapacity],
    ['eligible rows', 1 + maximumMatchCapacity],
    ['hypotheses', maximumMatchCapacity > 0 ? RIG_HYPOTHESIS_WORDS * hypothesisCount : 0]
  ] as const) {
    if (words === 0) continue;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      words * 4,
      'reduce the observation, camera, match or hypothesis count'
    );
  }

  const scratch = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const edges = scratch('edges', 'uint32', RIG_EDGE_WORDS * edgeCount);
  const retained = scratch(
    'retained',
    'float32',
    GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount * cameraCount
  );
  const control = scratch('control', 'uint32', RIG_CONTROL_WORDS);
  const matchScratch =
    maximumMatchCapacity > 0
      ? {
          header: scratch('match-header', 'uint32', 2),
          points: scratch('matches', 'float32', RIG_MATCH_WORDS * maximumMatchCapacity),
          eligibleRows: scratch('eligible', 'uint32', 1 + maximumMatchCapacity),
          hypotheses: scratch('hypotheses', 'uint32', RIG_HYPOTHESIS_WORDS * hypothesisCount)
        }
      : undefined;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-internal-refine`,
    operation: OPERATION,
    shapes: [[1]]
  });
  const nodes: GPUCommandNode<Parameters>[] = [];
  const add = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    nodes.push(createWGSLKernelNode(graph, {...kernel, id: `${id}-${name}`, operation: OPERATION}));
  const parameters = read('parameters', props.parameters);
  const edgesOut = write('edges', edges);

  for (const [edgeIndex, observation] of observations.entries()) {
    const prefix = `edge-${edgeIndex}`;
    const endpoints = {LEFT_CAMERA: observation.leftCamera, RIGHT_CAMERA: observation.rightCamera};
    if (observation.kind === 'known-target') {
      const {leftPose, rightPose} = observation;
      const leftTransform = leftPose.targetToCamera ?? leftPose.transform!;
      const rightTransform = rightPose.targetToCamera ?? rightPose.transform!;
      add(`${prefix}-target-pose`, {
        bindings: [
          read('leftTransform', leftTransform, 'f32'),
          read('rightTransform', rightTransform, 'f32'),
          read('leftValidity', leftPose.validity),
          read('rightValidity', rightPose.validity),
          edgesOut
        ],
        invocationCount: 1,
        constants: {...endpoints, EDGE_INDEX: edgeIndex},
        declarations:
          RIG_EDGE_POSE_WGSL +
          WRITE_RIG_EDGE_WGSL +
          ENDPOINTS_WGSL +
          EDGE_INDEX_WGSL +
          getTargetPoseWGSL('leftTransform', leftPose.transform !== undefined) +
          getTargetPoseWGSL('rightTransform', rightPose.transform !== undefined),
        body: RIG_TARGET_BODY
      });
      continue;
    }

    // Construction guarantees intrinsics, and any matches route gives nonzero scratch capacity.
    if (!intrinsics || !matchScratch) continue;
    const {header, points, eligibleRows, hypotheses} = matchScratch;
    const {matches, scale} = observation;
    const withDepth = scale.kind === 'depth';
    const matchCapacity = matches.leftRows.length;
    const {complete, converged, iterationLimitReached} = matches.status;
    const headerRead = read('header', header);
    const pointsRead = read('points', points, 'f32');
    const eligibleRead = read('eligibleRows', eligibleRows);
    const optics = read('intrinsics', intrinsics, 'f32');
    add(`${prefix}-match-header`, {
      bindings: [
        read('countIn', matches.status.count),
        read('requiredIn', matches.status.requiredCount),
        read('overflowIn', matches.status.overflow),
        write('header', header),
        ...(complete ? [read('completeIn', complete)] : []),
        ...(converged ? [read('convergedIn', converged)] : []),
        ...(iterationLimitReached ? [read('exhaustedIn', iterationLimitReached)] : [])
      ],
      invocationCount: 1,
      constants: {MATCH_CAPACITY: matchCapacity},
      declarations: RIG_EDGE_CODES_WGSL + 'override MATCH_CAPACITY: u32;',
      body: /* wgsl */ `
        let count = countIn[countInOffset];
        let incomplete = count > MATCH_CAPACITY || requiredIn[requiredInOffset] != count ||
          overflowIn[overflowInOffset] != 0u
          ${complete ? '|| completeIn[completeInOffset] != 1u' : ''}
          ${converged ? '|| convergedIn[convergedInOffset] == 0u' : ''}
          ${iterationLimitReached ? '|| exhaustedIn[exhaustedInOffset] != 0u' : ''};
        header[headerOffset] = select(count, 0u, incomplete);
        header[headerOffset + 1u] = select(EDGE_OK, EDGE_INPUT_INCOMPLETE, incomplete);
      `
    });
    add(`${prefix}-gather-matches`, {
      bindings: [
        headerRead,
        read('leftRows', matches.leftRows),
        read('rightRows', matches.rightRows),
        read('leftCoordinates', observation.leftCoordinates, 'f32'),
        read('rightCoordinates', observation.rightCoordinates, 'f32'),
        optics,
        write('points', points, 'f32'),
        ...(withDepth ? [read('depth', scale.depth, 'f32')] : [])
      ],
      constants: {
        ...endpoints,
        LEFT_COUNT: observation.leftCoordinates.length / 2,
        RIGHT_COUNT: observation.rightCoordinates.length / 2
      },
      declarations:
        RIG_FINITE_WGSL +
        GET_NAN_WGSL +
        GPU_CAMERA_GEOMETRY_WGSL +
        RIG_INTRINSICS_WGSL +
        ENDPOINTS_WGSL +
        'override LEFT_COUNT: u32; override RIGHT_COUNT: u32;',
      invocationCount: matchCapacity,
      body: getGatherRigMatchesBody(withDepth)
    });
    add(`${prefix}-compact-matches`, {
      bindings: [pointsRead, write('eligibleRows', eligibleRows)],
      constants: {MATCH_CAPACITY: matchCapacity},
      declarations: RIG_FINITE_WGSL + 'override MATCH_CAPACITY: u32;',
      invocationCount: 1,
      body: RIG_COMPACT_MATCHES_BODY
    });
    add(`${prefix}-hypotheses`, {
      bindings: [pointsRead, eligibleRead, optics, parameters, write('hypotheses', hypotheses)],
      constants: {...endpoints, EDGE_INDEX: edgeIndex},
      declarations: RIG_MATCH_POSE_WGSL + RIG_HYPOTHESIS_WGSL + ENDPOINTS_WGSL + EDGE_INDEX_WGSL,
      invocationCount: hypothesisCount,
      workgroupSize: 32,
      body: RIG_SAMPLE_BODY
    });
    add(`${prefix}-resolve`, {
      bindings: [
        headerRead,
        pointsRead,
        eligibleRead,
        optics,
        parameters,
        read('hypotheses', hypotheses),
        edgesOut,
        ...(withDepth ? [] : [read('baseline', scale.baseline, 'f32')])
      ],
      constants: {...endpoints, EDGE_INDEX: edgeIndex, HYPOTHESIS_COUNT: hypothesisCount},
      declarations:
        RIG_MATCH_POSE_WGSL +
        WRITE_RIG_EDGE_WGSL +
        RIG_REFIT_WGSL +
        (withDepth ? RIG_DEPTH_SCALE_WGSL : '') +
        ENDPOINTS_WGSL +
        EDGE_INDEX_WGSL +
        'override HYPOTHESIS_COUNT: u32;',
      invocationCount: 1,
      body: getRigResolveBody(withDepth)
    });
  }

  const smallGraphWGSL =
    RIG_EDGE_POSE_WGSL + RIG_CONTROL_WGSL + getRigGraphWGSL(cameraCount, edgeCount);
  const edgeInput = read('edges', edges);
  const retainedOut = write('retained', retained, 'f32');
  const controlOut = write('control', control);
  const controlIn = read('control', control);
  add('seed', {
    bindings: [edgeInput, retainedOut, controlOut, parameters, gate.binding],
    invocationCount: 1,
    declarations: smallGraphWGSL + RIG_PARAMETERS_WGSL + WRITE_RIG_POSE_WGSL,
    body: getSeedRigBody(gate.armWGSL, gate.disarmWGSL)
  });
  const refinementWGSL =
    smallGraphWGSL +
    GET_NAN_WGSL +
    RIG_PARAMETERS_WGSL +
    READ_RIG_POSE_WGSL +
    WRITE_RIG_POSE_WGSL +
    getRigRefinementWGSL(cameraCount);
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    add(`refine-${iteration}`, {
      ...gate.getGate(0),
      bindings: [edgeInput, retainedOut, controlOut, parameters],
      invocationCount: 1,
      declarations: refinementWGSL,
      body: RIG_REFINE_BODY
    });
    add(`stop-${iteration}`, {
      bindings: [controlIn, gate.binding],
      invocationCount: 1,
      declarations: RIG_CONTROL_WGSL,
      body: `if (control[controlOffset + FAILURE] != RIG_RUNNING ||
        control[controlOffset + CONVERGED] != 0u) { ${gate.disarmWGSL} }`
    });
  }

  add('publish-cameras', {
    bindings: [
      edgeInput,
      read('retained', retained, 'f32'),
      controlIn,
      write('cameraToRigOut', output.cameraToRig, 'f32'),
      write('validityOut', output.validity),
      write('residualsOut', output.residuals, 'f32'),
      write('edgeCountsOut', output.edgeCounts)
    ],
    invocationCount: cameraCount,
    declarations: smallGraphWGSL + GET_NAN_WGSL + READ_RIG_POSE_WGSL,
    body: RIG_PUBLISH_CAMERAS_BODY
  });
  add('publish-edges', {
    bindings: [edgeInput, write('edgeStatusOut', output.edgeStatus)],
    invocationCount: edgeCount,
    declarations: RIG_EDGE_CODES_WGSL,
    body: 'edgeStatusOut[edgeStatusOutOffset + index] = edges[edgesOffset + EDGE_WORDS * index + 2u];'
  });
  const {status} = output;
  add('publish-status', {
    bindings: [
      controlIn,
      write('codeOut', status.code),
      write('completeOut', status.complete),
      write('inputIncompleteOut', status.inputIncomplete),
      write('iterationCountOut', status.iterationCount),
      write('convergedOut', status.converged),
      write('iterationLimitReachedOut', status.iterationLimitReached)
    ],
    invocationCount: 1,
    constants: {MAXIMUM_ITERATIONS: maximumIterations},
    declarations:
      RIG_CONTROL_WGSL +
      `const ALL_CAMERAS = ${(1 << cameraCount) - 1}u;
      override MAXIMUM_ITERATIONS: u32;`,
    body: RIG_PUBLISH_STATUS_BODY
  });
  return nodes;
}
