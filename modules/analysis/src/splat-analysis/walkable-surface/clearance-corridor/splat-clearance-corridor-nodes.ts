// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COLLISION_SHAPE_BYTE_LENGTH} from '../../collision-query/splat-collision-query-kernels';
import type {GPUSplatScene} from '../../operations/splat-scene';
import type {GPUSplatClearanceCorridorOutput} from './gpu-splat-clearance-corridor';
import {
  CORRIDOR_CANDIDATE_LAYOUT_WGSL,
  CORRIDOR_CANDIDATE_WORDS,
  CORRIDOR_CHOICE_WORDS,
  CORRIDOR_CLASSIFICATION_BODY,
  CORRIDOR_CONTACT_WGSL,
  CORRIDOR_EVIDENCE_WGSL,
  CORRIDOR_PATH_WGSL,
  CORRIDOR_PREPARE_CANDIDATES_BODY,
  CORRIDOR_PREPARE_CANDIDATES_WGSL,
  CORRIDOR_PREPARE_SCENE_WGSL
} from './splat-clearance-corridor-kernels';
import {GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT} from './splat-clearance-corridor-parameters';

const OPERATION = 'GPUSplatClearanceCorridor';

export function getSplatClearanceCorridorNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  scene: GPUSplatScene,
  path: GraphDataView<'float32x3'>,
  output: GPUSplatClearanceCorridorOutput,
  parameterValues: GraphDataView<'float32'> | Float32Array
): GPUCommandNode<Parameters>[] {
  const sceneCount = scene.positions.length;
  const sectionCount = path.length - 1;
  const candidateCount = sectionCount * GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT;
  const {parameters, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    parameterValues
  );
  const invalidFlags = createTransientView(
    graph,
    `${id}-invalid-flags`,
    'uint32',
    path.length + sceneCount
  );
  const candidates = createTransientView(
    graph,
    `${id}-candidates`,
    'uint32',
    candidateCount * CORRIDOR_CANDIDATE_WORDS
  );
  const pathBinding = {name: 'path', view: path, type: 'u32', access: 'read'} as const;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-validate-path`,
      operation: OPERATION,
      invocationCount: path.length,
      bindings: [pathBinding, getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write')],
      declarations: CORRIDOR_PATH_WGSL,
      body: /* wgsl */ `
        let magnitudes = readCorridorWaypoint(index) & vec3u(0x7fffffffu);
        let limitWord = bitcast<u32>(MAXIMUM_LOCAL_DISTANCE);
        invalidFlags[invalidFlagsOffset + index] = u32(any(magnitudes > vec3u(limitWord)));
      `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-candidates`,
      operation: OPERATION,
      invocationCount: candidateCount,
      bindings: [
        pathBinding,
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('invalidFlags', invalidFlags),
        getWGSLKernelBinding('candidates', candidates, 'read_write')
      ],
      declarations: CORRIDOR_PREPARE_CANDIDATES_WGSL,
      body: CORRIDOR_PREPARE_CANDIDATES_BODY
    })
  );
  const failures =
    sceneCount > 0
      ? getCorridorFailures(
          graph,
          id,
          nodes,
          scene,
          path.length,
          parameters,
          invalidFlags,
          candidates
        )
      : undefined;
  const choices = createTransientView(
    graph,
    `${id}-choices`,
    'uint32',
    sectionCount * CORRIDOR_CHOICE_WORDS
  );
  const sectionStops = createTransientView(graph, `${id}-section-stops`, 'uint32', sectionCount);
  const unresolvedFlags = createTransientView(
    graph,
    `${id}-unresolved-flags`,
    'uint32',
    sectionCount
  );
  const firstStop = createTransientView(graph, `${id}-first-stop`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-classify-sections`,
      operation: OPERATION,
      invocationCount: sectionCount,
      bindings: [
        getWGSLKernelBinding('candidates', candidates),
        ...(failures ? [getWGSLKernelBinding('failures', failures)] : []),
        getWGSLKernelBinding('choices', choices, 'read_write'),
        getWGSLKernelBinding('sectionStops', sectionStops, 'read_write'),
        getWGSLKernelBinding('unresolvedFlags', unresolvedFlags, 'read_write')
      ],
      declarations:
        CORRIDOR_CANDIDATE_LAYOUT_WGSL +
        CORRIDOR_EVIDENCE_WGSL +
        /* wgsl */ `
        fn readCorridorFailure(candidateIndex: u32) -> u32 {
          return ${failures ? 'failures[failuresOffset + candidateIndex]' : 'NO_CORRIDOR_WITNESS'};
        }
      `,
      body: CORRIDOR_CLASSIFICATION_BODY
    })
  );
  for (const [name, input, destination, operation] of [
    ['first-stop', sectionStops, firstStop, 'min'],
    ['invalid-count', invalidFlags, output.status.invalidCount, 'sum'],
    ['unresolved-count', unresolvedFlags, output.status.unresolvedCount, 'sum']
  ] as const) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-${name}-reduction`,
        input,
        output: destination,
        operation
      }).getCommandNodes(graph)
    );
  }
  nodes.push(...getCorridorPublicationNodes(graph, id, candidates, choices, firstStop, output));
  return nodes;
}

function getCorridorFailures<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  scene: GPUSplatScene,
  waypointCount: number,
  parameters: GraphDataView<'float32'>,
  invalidFlags: GraphDataView<'uint32'>,
  candidates: GraphDataView<'uint32'>
): GraphDataView<'uint32'> {
  const sceneCount = scene.positions.length;
  const candidateCount = candidates.length / CORRIDOR_CANDIDATE_WORDS;
  const preparedScene = createTransientView(
    graph,
    `${id}-scene-shapes`,
    'uint32',
    (sceneCount * SPLAT_COLLISION_SHAPE_BYTE_LENGTH) / 4
  );
  const pairEvidence = createTransientView(
    graph,
    `${id}-pair-evidence`,
    'uint32',
    sceneCount * candidateCount
  );
  const segmentOffsets = createTransientView(graph, `${id}-segments`, 'uint32', candidateCount + 1);
  const failures = createTransientView(graph, `${id}-candidate-failures`, 'uint32', candidateCount);
  nodes.push(
    createPrepareSceneNode(graph, id, scene, waypointCount, preparedScene, invalidFlags),
    createWGSLKernelNode(graph, {
      id: `${id}-write-segments`,
      operation: OPERATION,
      invocationCount: candidateCount + 1,
      bindings: [getWGSLKernelBinding('segments', segmentOffsets, 'read_write')],
      declarations: 'override SCENE_COUNT: u32;',
      constants: {SCENE_COUNT: sceneCount},
      body: 'segments[segmentsOffset + index] = SCENE_COUNT * index;'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-test-pairs`,
      operation: OPERATION,
      invocationCount: pairEvidence.length,
      workgroupSize: 64,
      bindings: [
        getWGSLKernelBinding('candidates', candidates),
        getWGSLKernelBinding('preparedScene', preparedScene),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('pairEvidence', pairEvidence, 'read_write')
      ],
      declarations: CORRIDOR_CONTACT_WGSL,
      constants: {SCENE_COUNT: sceneCount},
      body: /* wgsl */ `
        let candidateBase = candidatesOffset + (index / SCENE_COUNT) * CANDIDATE_WORDS;
        pairEvidence[pairEvidenceOffset + index] = testCorridorContact(candidateBase, index % SCENE_COUNT);
      `
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-reduce-pair-evidence`,
      input: pairEvidence,
      segmentOffsets,
      output: failures,
      operation: 'min'
    }).getCommandNodes(graph)
  );
  return failures;
}

function createPrepareSceneNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {positions, scales, rotations, opacities, mask}: GPUSplatScene,
  waypointCount: number,
  preparedScene: GraphDataView<'uint32'>,
  invalidFlags: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-scene`,
    operation: OPERATION,
    invocationCount: positions.length,
    bindings: [
      {name: 'scenePositions', view: positions, type: 'u32', access: 'read'},
      {name: 'sceneScales', view: scales, type: 'u32', access: 'read'},
      getWGSLKernelBinding('sceneRotations', rotations),
      getWGSLKernelBinding('sceneOpacities', opacities),
      ...(mask ? [getWGSLKernelBinding('sceneMask', mask)] : []),
      getWGSLKernelBinding('preparedScene', preparedScene, 'read_write'),
      getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write')
    ],
    declarations: CORRIDOR_PREPARE_SCENE_WGSL + 'override WAYPOINT_COUNT: u32;',
    constants: {WAYPOINT_COUNT: waypointCount},
    body: /* wgsl */ `
      let base = preparedSceneOffset + index * COLLISION_SHAPE_WORD_COUNT;
      let flagIndex = invalidFlagsOffset + WAYPOINT_COUNT + index;
      ${
        mask
          ? /* wgsl */ `
        if (sceneMask[sceneMaskOffset + index] == 0u) {
          invalidFlags[flagIndex] = 0u;
          preparedScene[base + 3u] = SCENE_SKIPPED;
          return;
        }
      `
          : ''
      }
      let positionBase = scenePositionsOffset + 3u * index;
      let scaleBase = sceneScalesOffset + 3u * index;
      let rotationBase = sceneRotationsOffset + 4u * index;
      let center = vec3u(scenePositions[positionBase], scenePositions[positionBase + 1u], scenePositions[positionBase + 2u]);
      let radiusWords = vec3u(sceneScales[scaleBase], sceneScales[scaleBase + 1u], sceneScales[scaleBase + 2u]);
      let rotation = vec4f(sceneRotations[rotationBase], sceneRotations[rotationBase + 1u],
        sceneRotations[rotationBase + 2u], sceneRotations[rotationBase + 3u]);
      // Apply the same raw centre/scale and shared quaternion/opacity checks as the collision query.
      let valid = all((center & vec3u(0x7fffffffu)) < vec3u(0x7f800000u)) &&
        all(radiusWords > vec3u(0u)) && all(radiusWords < vec3u(0x7f800000u)) &&
        isSplatRowValid(vec3f(0.0), vec3f(1.0), rotation, sceneOpacities[sceneOpacitiesOffset + index]);
      invalidFlags[flagIndex] = u32(!valid);
      preparedScene[base + 3u] = select(SCENE_INVALID, SCENE_READY, valid);
      if (!valid) { return; }
      let axes = getSplatRotationMatrix(rotation);
      preparedScene[base] = center.x;
      preparedScene[base + 1u] = center.y;
      preparedScene[base + 2u] = center.z;
      storeCorridorAxis(base + 4u, axes[0], radiusWords.x);
      storeCorridorAxis(base + 8u, axes[1], radiusWords.y);
      storeCorridorAxis(base + 12u, axes[2], radiusWords.z);
    `
  });
}

function getCorridorPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  candidates: GraphDataView<'uint32'>,
  choices: GraphDataView<'uint32'>,
  firstStop: GraphDataView<'uint32'>,
  output: GPUSplatClearanceCorridorOutput
): GPUCommandNode<Parameters>[] {
  const {positions, radii, clearance, validity, obstacleIds, rowStatus, status} = output;
  const sectionCount = validity.length;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-publish-geometry`,
      operation: OPERATION,
      invocationCount: sectionCount,
      bindings: [
        getWGSLKernelBinding('candidates', candidates),
        getWGSLKernelBinding('choices', choices),
        getWGSLKernelBinding('firstStop', firstStop),
        {name: 'positions', view: positions, type: 'u32', access: 'read_write'},
        {name: 'radii', view: radii, type: 'u32', access: 'read_write'},
        {name: 'clearance', view: clearance, type: 'u32', access: 'read_write'},
        getWGSLKernelBinding('validity', validity, 'read_write')
      ],
      declarations: CORRIDOR_CANDIDATE_LAYOUT_WGSL + CORRIDOR_EVIDENCE_WGSL,
      body: /* wgsl */ `
        let outputBase = positionsOffset + 3u * index;
        let live = index < firstStop[firstStopOffset];
        var center = vec3u(0x7fc00000u);
        var radiusWord = 0x7fc00000u;
        var clearanceWord = 0x7fc00000u;
        if (live) {
          let chosen = choices[choicesOffset + index * CORRIDOR_CHOICE_WORDS];
          let base = candidatesOffset + chosen * CANDIDATE_WORDS;
          center = vec3u(candidates[base], candidates[base + 1u], candidates[base + 2u]);
          radiusWord = candidates[base + CANDIDATE_RADIUS];
          clearanceWord = candidates[base + CANDIDATE_CLEARANCE];
        }
        positions[outputBase] = center.x;
        positions[outputBase + 1u] = center.y;
        positions[outputBase + 2u] = center.z;
        radii[radiiOffset + index] = radiusWord;
        clearance[clearanceOffset + index] = clearanceWord;
        validity[validityOffset + index] = u32(live);
      `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-diagnostics`,
      operation: OPERATION,
      invocationCount: sectionCount,
      bindings: [
        getWGSLKernelBinding('choices', choices),
        getWGSLKernelBinding('obstacleIds', obstacleIds, 'read_write'),
        getWGSLKernelBinding('rowStatus', rowStatus, 'read_write')
      ],
      declarations: CORRIDOR_EVIDENCE_WGSL,
      body: /* wgsl */ `
        let base = choicesOffset + index * CORRIDOR_CHOICE_WORDS;
        obstacleIds[obstacleIdsOffset + index] = choices[base + 1u];
        rowStatus[rowStatusOffset + index] = choices[base + 2u];
      `
    })
  ];
  // Separate dispatches let callers pack all scalar destinations at disjoint offsets in one buffer.
  for (const [name, destination, expression] of [
    ['first-blocked-or-unresolved-section', output.firstBlockedOrUnresolvedSection, 'stop'],
    ['count', status.count, `min(stop, ${sectionCount}u)`],
    ['complete', status.complete, 'u32(stop == NO_CORRIDOR_WITNESS)']
  ] as const) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-${name}`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('firstStop', firstStop),
          getWGSLKernelBinding('destination', destination, 'read_write')
        ],
        declarations: CORRIDOR_EVIDENCE_WGSL,
        body: `let stop = firstStop[firstStopOffset]; destination[destinationOffset] = ${expression};`
      })
    );
  }
  return nodes;
}
