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
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUSplatWalkableSurfaceCapsules,
  GPUSplatWalkableSurfaceCollisionOutput
} from './gpu-splat-walkable-surface';
import {WALKABLE_CAPSULE_WGSL, WALKABLE_FRAME_WGSL} from './splat-walkable-surface-kernels';

const OPERATION = 'GPUSplatWalkableSurface';

export function getSplatWalkableCapsuleNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  capsules: GPUSplatWalkableSurfaceCapsules,
  output: GPUSplatWalkableSurfaceCollisionOutput,
  frame: GraphDataView<'float32'>,
  prepared: GraphDataView<'uint32'>,
  sceneCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {positions, radii, halfLengths} = capsules;
  const capsuleCount = positions.length;
  const invalidFlags = createTransientView(
    graph,
    `${id}-capsule-invalid-flags`,
    'uint32',
    capsuleCount
  );
  const unresolvedFlags = createTransientView(
    graph,
    `${id}-capsule-unresolved-flags`,
    'uint32',
    capsuleCount
  );
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (capsuleCount > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-validate-capsules`,
        operation: OPERATION,
        invocationCount: capsuleCount,
        bindings: [
          getWGSLKernelBinding('positions', positions),
          getWGSLKernelBinding('radii', radii),
          getWGSLKernelBinding('halfLengths', halfLengths),
          getWGSLKernelBinding('frame', frame),
          getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write')
        ],
        declarations: WALKABLE_FRAME_WGSL + CAPSULE_POSITION_WGSL,
        body: /* wgsl */ `
        let center = readNavCapsuleCenter(index);
        let valid = isNavScalarInRange(center.x, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(center.y, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(center.z, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(radii[radiiOffset + index], MINIMUM_BODY_RADIUS, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(halfLengths[halfLengthsOffset + index], 0.0, MAXIMUM_LOCAL_DISTANCE);
        invalidFlags[invalidFlagsOffset + index] = u32(!valid);
      `
      })
    );
    const capsuleCodes =
      sceneCount > 0
        ? getSplatWalkableCapsulePairCodes(
            graph,
            id,
            nodes,
            capsules,
            prepared,
            invalidFlags,
            sceneCount
          )
        : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-capsules`,
        operation: OPERATION,
        invocationCount: capsuleCount,
        bindings: [
          getWGSLKernelBinding('frame', frame),
          getWGSLKernelBinding('invalidFlags', invalidFlags),
          ...(capsuleCodes ? [getWGSLKernelBinding('capsuleCodes', capsuleCodes)] : []),
          getWGSLKernelBinding('collides', output.collides, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write'),
          getWGSLKernelBinding('unresolvedFlags', unresolvedFlags, 'read_write')
        ],
        declarations: WALKABLE_FRAME_WGSL,
        body: /* wgsl */ `
        let validInput = invalidFlags[invalidFlagsOffset + index] == 0u;
        let code = ${capsuleCodes ? 'capsuleCodes[capsuleCodesOffset + index]' : '0u'};
        let unresolved = validInput && (!isNavFrameValid() || code == 2u);
        collides[collidesOffset + index] = u32(validInput && (unresolved || code == 1u));
        validity[validityOffset + index] = u32(validInput && !unresolved);
        unresolvedFlags[unresolvedFlagsOffset + index] = u32(unresolved);
      `
      })
    );
  }
  const {invalidCount, unresolvedCount, complete} = output.status;
  nodes.push(
    ...getSplatWalkableCountNodes(
      graph,
      `${id}-capsules-invalid-count`,
      invalidFlags,
      invalidCount,
      'sum'
    ),
    ...getSplatWalkableCountNodes(
      graph,
      `${id}-capsules-unresolved-count`,
      unresolvedFlags,
      unresolvedCount,
      'sum'
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-capsules-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('invalidCount', invalidCount),
        getWGSLKernelBinding('unresolvedCount', unresolvedCount),
        getWGSLKernelBinding('complete', complete, 'read_write')
      ],
      body: 'complete[completeOffset] = u32(invalidCount[invalidCountOffset] == 0u && unresolvedCount[unresolvedCountOffset] == 0u);'
    })
  );
  return nodes;
}

const CAPSULE_POSITION_WGSL = /* wgsl */ `
fn readNavCapsuleCenter(capsuleIndex: u32) -> vec3f {
  let base = positionsOffset + 3u * capsuleIndex;
  return vec3f(positions[base], positions[base + 1u], positions[base + 2u]);
}
`;

function getSplatWalkableCapsulePairCodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  {positions, radii, halfLengths}: GPUSplatWalkableSurfaceCapsules,
  prepared: GraphDataView<'uint32'>,
  invalidFlags: GraphDataView<'uint32'>,
  sceneCount: number
): GraphDataView<'uint32'> {
  const capsuleCount = positions.length;
  const pairCount = sceneCount * capsuleCount;
  const pairCodes = createTransientView(graph, `${id}-capsule-pair-codes`, 'uint32', pairCount);
  const capsuleCodes = createTransientView(graph, `${id}-capsule-codes`, 'uint32', capsuleCount);
  const segmentOffsets = createTransientView(
    graph,
    `${id}-capsule-segment-offsets`,
    'uint32',
    capsuleCount + 1
  );
  const declarations = 'override SCENE_COUNT: u32;';
  const constants = {SCENE_COUNT: sceneCount};
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-capsule-segments`,
      operation: OPERATION,
      invocationCount: capsuleCount + 1,
      bindings: [getWGSLKernelBinding('segments', segmentOffsets, 'read_write')],
      constants,
      declarations,
      body: 'segments[segmentsOffset + index] = SCENE_COUNT * index;'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-test-capsule-pairs`,
      operation: OPERATION,
      invocationCount: pairCount,
      bindings: [
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('radii', radii),
        getWGSLKernelBinding('halfLengths', halfLengths),
        getWGSLKernelBinding('prepared', prepared),
        getWGSLKernelBinding('invalidFlags', invalidFlags),
        getWGSLKernelBinding('pairCodes', pairCodes, 'read_write')
      ],
      constants,
      declarations: declarations + WALKABLE_CAPSULE_WGSL + CAPSULE_POSITION_WGSL,
      body: /* wgsl */ `
        let capsuleIndex = index / SCENE_COUNT;
        let base = preparedOffset + (index % SCENE_COUNT) * SHAPE_WORDS;
        let shapeState = prepared[base + SHAPE_STATE];
        var code = 0u;
        if (invalidFlags[invalidFlagsOffset + capsuleIndex] == 0u) {
          if (shapeState == SHAPE_READY) {
            code = getNavCapsuleContact(readNavEllipsoid(base), readNavCapsuleCenter(capsuleIndex),
              radii[radiiOffset + capsuleIndex], halfLengths[halfLengthsOffset + capsuleIndex]);
          } else if (shapeState != SHAPE_SKIPPED) {
            code = 2u;
          }
        }
        pairCodes[pairCodesOffset + index] = code;
      `
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-reduce-capsule-pairs`,
      input: pairCodes,
      segmentOffsets,
      output: capsuleCodes,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  return capsuleCodes;
}

export function getSplatWalkableCountNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GraphDataView<'uint32'>,
  output: GraphDataView<'uint32'>,
  operation: 'sum' | 'max'
): readonly GPUCommandNode<Parameters>[] {
  if (input.length === 0) {
    return [
      createFillNode(graph, {id, operation: OPERATION, view: output, type: 'u32', value: '0u'})
    ];
  }
  return new GPUReduction({id, input, output, operation}).getCommandNodes(graph);
}
