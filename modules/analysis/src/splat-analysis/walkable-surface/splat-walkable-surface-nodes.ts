// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  COMPONENT_WORKGROUP_SIZE,
  getComponentForestNodes
} from '../../analysis-core/kernels/raster-component-forest';
import {SPLAT_COVARIANCE_WGSL} from '../operations/splat-covariance-wgsl';
import type {SplatWalkableSurfacePlan} from './gpu-splat-walkable-surface';
import {
  getSplatWalkableCapsuleNodes,
  getSplatWalkableCountNodes
} from './splat-walkable-surface-capsule-nodes';
import {
  WALKABLE_COST_BODY_WGSL,
  WALKABLE_COST_WGSL,
  WALKABLE_FLOOR_BODY_WGSL,
  WALKABLE_FLOOR_WGSL,
  WALKABLE_FRAME_WGSL,
  WALKABLE_LATTICE_VALIDATION_WGSL,
  WALKABLE_SCATTER_BODY_WGSL,
  WALKABLE_SCATTER_WGSL,
  WALKABLE_SHAPE_WGSL
} from './splat-walkable-surface-kernels';
import {
  MINIMUM_AXIS_RATIO,
  PREPARED_SPLAT_WORD_COUNT,
  WALKABLE_VOXEL_WORD_COUNT
} from './splat-walkable-surface-parameters';

const OPERATION = 'GPUSplatWalkableSurface';

export function getSplatWalkableSurfaceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatWalkableSurfacePlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, grid, scene, output, cellCount, layerCount, maximumReachCells, capsules} = plan;
  const {occupancy, status} = output;
  const {parameters: lattice, nodes: latticeNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-lattice`,
    plan.latticeValues
  );
  const {parameters: frame, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-frame`,
    plan.frameValues
  );
  const nodes = [...latticeNodes, ...parameterNodes];
  const voxelCount = cellCount * layerCount;
  const sceneCount = scene.positions.length;
  const voxels = createTransientView(
    graph,
    `${id}-layer-accumulator`,
    'uint32',
    WALKABLE_VOXEL_WORD_COUNT * voxelCount
  );
  const prepared = createTransientView(
    graph,
    `${id}-prepared`,
    'uint32',
    PREPARED_SPLAT_WORD_COUNT * sceneCount
  );
  const invalidFlags = createTransientView(graph, `${id}-invalid-flags`, 'uint32', sceneCount);
  const unresolvedFlags = createTransientView(
    graph,
    `${id}-unresolved-flags`,
    'uint32',
    sceneCount
  );
  const reachFlags = createTransientView(graph, `${id}-reach-flags`, 'uint32', sceneCount);
  const latticeReady = createTransientView(graph, `${id}-lattice-ready`, 'uint32', 1);
  const ready = createTransientView(graph, `${id}-raster-ready`, 'uint32', 1);
  const floors = createTransientView(graph, `${id}-floors`, 'float32x2', cellCount);
  const shapeConstants = {WIDTH: grid.width, HEIGHT: grid.height, LAYERS: layerCount};
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-validate-lattice`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('lattice', lattice),
        getWGSLKernelBinding('latticeReady', latticeReady, 'read_write')
      ],
      constants: shapeConstants,
      declarations: WALKABLE_LATTICE_VALIDATION_WGSL,
      body: 'latticeReady[latticeReadyOffset] = u32(isNavLatticeValid());'
    }),
    createFillNode(graph, {
      id: `${id}-clear-layers`,
      operation: OPERATION,
      view: voxels,
      type: 'u32',
      value: '0u'
    })
  );

  if (sceneCount > 0) {
    nodes.push(createPrepareSceneNode(graph, plan, frame, prepared));
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-slice-ellipsoids`,
        operation: OPERATION,
        invocationCount: sceneCount,
        bindings: [
          getWGSLKernelBinding('lattice', lattice),
          getWGSLKernelBinding('latticeReady', latticeReady),
          getWGSLKernelBinding('prepared', prepared),
          getWGSLKernelBinding('voxels', voxels, 'atomic'),
          getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write'),
          getWGSLKernelBinding('unresolvedFlags', unresolvedFlags, 'read_write'),
          getWGSLKernelBinding('reachFlags', reachFlags, 'read_write')
        ],
        constants: {...shapeConstants, MAXIMUM_REACH: maximumReachCells},
        declarations: WALKABLE_SCATTER_WGSL,
        body: WALKABLE_SCATTER_BODY_WGSL
      })
    );
  }

  for (const [name, input, destination, operation] of [
    ['invalid-count', invalidFlags, status.invalidCount, 'sum'],
    ['unresolved-count', unresolvedFlags, status.unresolvedCount, 'sum'],
    ['candidate-overflow', reachFlags, status.candidateOverflow, 'max']
  ] as const) {
    nodes.push(
      ...getSplatWalkableCountNodes(graph, `${id}-${name}`, input, destination, operation)
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-raster-ready`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('frame', frame),
        getWGSLKernelBinding('latticeReady', latticeReady),
        getWGSLKernelBinding('invalidCount', status.invalidCount),
        getWGSLKernelBinding('unresolvedCount', status.unresolvedCount),
        getWGSLKernelBinding('candidateOverflow', status.candidateOverflow),
        getWGSLKernelBinding('ready', ready, 'read_write')
      ],
      declarations: WALKABLE_FRAME_WGSL,
      body: /* wgsl */ `
        ready[readyOffset] = u32(latticeReady[latticeReadyOffset] != 0u && isNavFrameValid() &&
          invalidCount[invalidCountOffset] == 0u &&
          unresolvedCount[unresolvedCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u);
      `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-occupancy`,
      operation: OPERATION,
      invocationCount: voxelCount,
      bindings: [
        getWGSLKernelBinding('voxels', voxels),
        getWGSLKernelBinding('occupancy', occupancy, 'read_write')
      ],
      body: /* wgsl */ `
        occupancy[occupancyOffset + index] =
          u32(voxels[voxelsOffset + ${WALKABLE_VOXEL_WORD_COUNT}u * index] != 0u);
      `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-choose-floors`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('lattice', lattice),
        getWGSLKernelBinding('frame', frame),
        getWGSLKernelBinding('voxels', voxels),
        getWGSLKernelBinding('ready', ready),
        getWGSLKernelBinding('floors', floors, 'read_write')
      ],
      constants: shapeConstants,
      declarations: WALKABLE_FLOOR_WGSL,
      body: WALKABLE_FLOOR_BODY_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-slowness`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('lattice', lattice),
        getWGSLKernelBinding('frame', frame),
        getWGSLKernelBinding('floors', floors),
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        {name: 'elevation', view: output.elevation, type: 'u32', access: 'read_write'},
        {name: 'slowness', view: output.slowness, type: 'u32', access: 'read_write'}
      ],
      constants: {WIDTH: grid.width, HEIGHT: grid.height},
      declarations: WALKABLE_COST_WGSL,
      body: WALKABLE_COST_BODY_WGSL
    })
  );
  nodes.push(...getSplatWalkableRegionNodes(graph, plan));
  const {collisions} = output;
  if (capsules && collisions) {
    nodes.push(
      ...getSplatWalkableCapsuleNodes(graph, id, capsules, collisions, frame, prepared, sceneCount)
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('ready', ready),
        getWGSLKernelBinding('converged', status.converged),
        ...(collisions
          ? [getWGSLKernelBinding('collisionComplete', collisions.status.complete)]
          : []),
        getWGSLKernelBinding('approximation', status.approximation, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: /* wgsl */ `
      approximation[approximationOffset] = 1u;
      complete[completeOffset] = u32(ready[readyOffset] != 0u && converged[convergedOffset] != 0u
        ${collisions ? '&& collisionComplete[collisionCompleteOffset] != 0u' : ''});
    `
    })
  );
  return nodes;
}

function createPrepareSceneNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, scene}: SplatWalkableSurfacePlan,
  frame: GraphDataView<'float32'>,
  prepared: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {positions, scales, rotations, opacities, mask} = scene;
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-scene`,
    operation: OPERATION,
    invocationCount: positions.length,
    bindings: [
      getWGSLKernelBinding('positions', positions),
      getWGSLKernelBinding('scales', scales),
      getWGSLKernelBinding('rotations', rotations),
      getWGSLKernelBinding('opacities', opacities),
      ...(mask ? [getWGSLKernelBinding('sceneMask', mask)] : []),
      getWGSLKernelBinding('frame', frame),
      getWGSLKernelBinding('prepared', prepared, 'read_write')
    ],
    declarations:
      SPLAT_COVARIANCE_WGSL +
      WALKABLE_FRAME_WGSL +
      WALKABLE_SHAPE_WGSL +
      /* wgsl */ `
      fn storeNavShapeGroup(base: u32, values: vec3f, fourth: u32) {
        prepared[base] = bitcast<u32>(values.x);
        prepared[base + 1u] = bitcast<u32>(values.y);
        prepared[base + 2u] = bitcast<u32>(values.z);
        prepared[base + 3u] = fourth;
      }
    `,
    body: /* wgsl */ `
      let base = preparedOffset + SHAPE_WORDS * index;
      prepared[base + SHAPE_STATE] = SHAPE_SKIPPED;
      ${mask ? 'if (sceneMask[sceneMaskOffset + index] == 0u) { return; }' : ''}
      let positionBase = positionsOffset + 3u * index;
      let scaleBase = scalesOffset + 3u * index;
      let rotationBase = rotationsOffset + 4u * index;
      let center = vec3f(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
      let deviations = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
      let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
        rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
      let opacity = opacities[opacitiesOffset + index];
      if (!isSplatRowValid(center, deviations, rotation, opacity)) {
        prepared[base + SHAPE_STATE] = SHAPE_INVALID;
        return;
      }
      if (!isNavFrameValid() || opacity < frame[frameOffset + FRAME_MINIMUM_OPACITY]) { return; }
      let radii = deviations * frame[frameOffset + FRAME_SIGMA];
      let largest = max(radii.x, max(radii.y, radii.z));
      let smallest = min(radii.x, min(radii.y, radii.z));
      if (any(abs(center) > vec3f(MAXIMUM_LOCAL_DISTANCE)) || !isFiniteValue(largest) ||
          largest > MAXIMUM_LOCAL_DISTANCE || smallest < MINIMUM_BODY_RADIUS ||
          smallest < largest * ${getWGSLFloatLiteral(MINIMUM_AXIS_RATIO)}) {
        prepared[base + SHAPE_STATE] = SHAPE_UNRESOLVED;
        return;
      }
      let axes = getSplatRotationMatrix(rotation);
      storeNavShapeGroup(base, center, SHAPE_READY);
      storeNavShapeGroup(base + 4u, axes[0], bitcast<u32>(radii.x));
      storeNavShapeGroup(base + 8u, axes[1], bitcast<u32>(radii.y));
      storeNavShapeGroup(base + 12u, axes[2], bitcast<u32>(radii.z));
    `
  });
}

function getSplatWalkableRegionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, grid, regionInput, cellCount, maximumIterations, output}: SplatWalkableSurfacePlan
): readonly GPUCommandNode<Parameters>[] {
  const regionId = `${id}-regions`;
  const {layout} = preflightWGSLKernelNode(graph, {
    id: regionId,
    operation: OPERATION,
    bindings: [],
    invocationCount: cellCount,
    workgroupSize: COMPONENT_WORKGROUP_SIZE
  });
  const vertexMask = createTransientView(graph, `${regionId}-vertex-mask`, 'uint32', cellCount);
  const parents = createTransientView(graph, `${regionId}-parents`, 'uint32', cellCount);
  const ready = createTransientView(graph, `${regionId}-forest-ready`, 'uint32', 1);
  const {converged, iterationLimitReached} = output.status;
  return [
    ...getComponentForestNodes(
      graph,
      regionId,
      OPERATION,
      {grid, input: regionInput, connectivity: 4, maximumIterations},
      output.status,
      vertexMask,
      parents,
      ready,
      layout.x * layout.y * layout.z
    ),
    createWGSLKernelNode(graph, {
      id: `${regionId}-labels`,
      operation: OPERATION,
      variant: 'minimum-cell-labels',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('parents', parents),
        getWGSLKernelBinding('labels', output.regionLabels, 'read_write')
      ],
      body: 'labels[labelsOffset + index] = parents[parentsOffset + index];'
    }),
    createWGSLKernelNode(graph, {
      id: `${regionId}-status`,
      operation: OPERATION,
      variant: 'component-status',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('converged', converged),
        getWGSLKernelBinding('iterationLimitReached', iterationLimitReached, 'read_write')
      ],
      body: 'iterationLimitReached[iterationLimitReachedOffset] = u32(converged[convergedOffset] == 0u);'
    })
  ];
}
