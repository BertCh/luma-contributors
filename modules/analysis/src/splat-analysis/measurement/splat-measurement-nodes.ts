// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUBVH} from '@luma.gl/graph/gpu-spatial-index';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSplatToMesh, GPU_SPLAT_TO_MESH_PARAMETER_LENGTH} from '../operations/gpu-splat-to-mesh';
import {
  GPUSplatToVoxelGrid,
  GPU_SPLAT_TO_VOXEL_GRID_PARAMETER_LENGTH
} from '../operations/gpu-splat-to-voxel-grid';
import {SPLAT_COVARIANCE_WGSL} from '../operations/splat-covariance-wgsl';
import type {GPUSplatScene} from '../operations/splat-scene';
import type {GPUSplatVoxelGrid} from '../operations/splat-voxel-grid';
import type {
  GPUSplatMeasurementOutput,
  GPUSplatMeasurementQueries,
  GPUSplatMeasurementStatus
} from './gpu-splat-measurement';
import {addSplatMeasurementDistanceNodes} from './splat-measurement-distance-nodes';
import {
  SPLAT_MEASUREMENT_GEOMETRY_WGSL,
  SPLAT_MEASUREMENT_READ_TRIANGLE_WGSL
} from './splat-measurement-kernels';
import {
  addSplatMeasurementPageNodes,
  type SplatMeasurementScenePlan
} from './splat-measurement-pages';
import {
  getSplatMeasurementParameterWGSL,
  MEASUREMENT_INVALID_WORD,
  MEASUREMENT_UNRESOLVED_WORD,
  SPLAT_MEASUREMENT_OPERATION
} from './splat-measurement-parameters';

const MEASUREMENT_CANDIDATE_OVERFLOW_WORD = 1;
const MEASUREMENT_INCOMPLETE_WORD = 3;
const MEASUREMENT_DIAGNOSTIC_LENGTH = 4;

type SplatMeasurementNodeProps = {
  id: string;
  scene: SplatMeasurementScenePlan;
  comparisonScene?: SplatMeasurementScenePlan;
  queries?: GPUSplatMeasurementQueries;
  queryCount: number;
  grid: GPUSplatVoxelGrid;
  cellCount: number;
  triangleCapacity: number;
  leafCapacity: number;
  maximumReachCells: number;
  maximumVisitedNodes: number;
  minimumIsovalue: number;
  parameterValues: GraphDataView<'float32'> | Float32Array;
  output: GPUSplatMeasurementOutput;
};

export type MeasurementMesh = {
  density: GraphDataView<'float32'>;
  positions: GraphDataView<'float32x3'>;
  count: GraphDataView<'uint32'>;
};

export function getSplatMeasurementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SplatMeasurementNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, grid, scene, comparisonScene, queries, queryCount, output} = props;
  const {parameters, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    props.parameterValues
  );
  const diagnostics = createTransientView(
    graph,
    `${id}-diagnostics`,
    'uint32',
    MEASUREMENT_DIAGNOSTIC_LENGTH
  );
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-diagnostics`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      view: diagnostics,
      type: 'u32',
      value: '0u'
    })
  );
  const stageParameters = addStageParameterNode(
    graph,
    nodes,
    id,
    grid.dimensions,
    parameters,
    props.minimumIsovalue
  );
  const surface = addSurfaceNodes(
    graph,
    nodes,
    `${id}-primary`,
    scene,
    props,
    stageParameters,
    diagnostics
  );
  if (output.surfaceArea) {
    addSurfaceAreaNodes(graph, nodes, id, surface, output.surfaceArea);
  }
  const visitLimit = props.maximumVisitedNodes;
  if ((queries && output.queries && queryCount > 0) || output.signedDistanceField) {
    const hierarchy = addHierarchyNodes(graph, nodes, `${id}-primary`, surface, props.leafCapacity);
    if (queries && output.queries && queryCount > 0) {
      addSplatMeasurementDistanceNodes(
        graph,
        nodes,
        `${id}-geometry`,
        hierarchy,
        visitLimit,
        diagnostics,
        {kind: 'geometry', queries, length: queryCount, output: output.queries}
      );
    }
    if (output.signedDistanceField) {
      addSplatMeasurementDistanceNodes(
        graph,
        nodes,
        `${id}-field`,
        hierarchy,
        visitLimit,
        diagnostics,
        {
          kind: 'field',
          length: props.cellCount,
          dimensions: grid.dimensions,
          density: surface.density,
          parameters: stageParameters.mesh,
          output: output.signedDistanceField
        }
      );
    }
  }

  if (comparisonScene && output.comparison) {
    const comparison = addSurfaceNodes(
      graph,
      nodes,
      `${id}-secondary`,
      comparisonScene,
      props,
      stageParameters,
      diagnostics
    );
    const hierarchy = addHierarchyNodes(
      graph,
      nodes,
      `${id}-secondary`,
      comparison,
      props.leafCapacity
    );
    addSplatMeasurementDistanceNodes(
      graph,
      nodes,
      `${id}-comparison`,
      hierarchy,
      visitLimit,
      diagnostics,
      {kind: 'comparison', length: props.triangleCapacity, mesh: surface, output: output.comparison}
    );
  }
  nodes.push(createStatusNode(graph, id, diagnostics, stageParameters.valid, output.status));
  return nodes;
}

type StageParameters = {
  voxel: GraphDataView<'float32'>;
  mesh: GraphDataView<'float32'>;
  valid: GraphDataView<'uint32'>;
};

function addStageParameterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  dimensions: GPUSplatVoxelGrid['dimensions'],
  parameters: GraphDataView<'float32'>,
  minimumIsovalue: number
): StageParameters {
  const voxel = createTransientView(
    graph,
    `${id}-voxel-parameters`,
    'float32',
    GPU_SPLAT_TO_VOXEL_GRID_PARAMETER_LENGTH
  );
  const mesh = createTransientView(
    graph,
    `${id}-mesh-parameters`,
    'float32',
    GPU_SPLAT_TO_MESH_PARAMETER_LENGTH
  );
  const valid = createTransientView(graph, `${id}-parameter-validity`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-pack-stages`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('voxelParameters', voxel, 'read_write'),
        getWGSLKernelBinding('meshParameters', mesh, 'read_write'),
        getWGSLKernelBinding('frameValidity', valid, 'read_write')
      ],
      declarations: GET_NAN_WGSL + getSplatMeasurementParameterWGSL(dimensions, minimumIsovalue),
      body: /* wgsl */ `
      let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
        parameters[parametersOffset + 2u]);
      let cellSize = parameters[parametersOffset + 3u];
      let sigma = parameters[parametersOffset + 4u];
      let isovalue = parameters[parametersOffset + 5u];
      let valid = validMeasurementParameters(origin, cellSize, sigma, isovalue);
      frameValidity[frameValidityOffset] = select(0u, 1u, valid);
      let safeOrigin = select(vec3f(0.0), origin, valid);
      let safeCellSize = select(1.0, cellSize, valid);

      voxelParameters[voxelParametersOffset] = safeOrigin.x;
      voxelParameters[voxelParametersOffset + 1u] = safeOrigin.y;
      voxelParameters[voxelParametersOffset + 2u] = safeOrigin.z;
      voxelParameters[voxelParametersOffset + 3u] = safeCellSize;
      voxelParameters[voxelParametersOffset + 4u] = select(0.0, sigma, valid);
      voxelParameters[voxelParametersOffset + 5u] = 0.0;

      meshParameters[meshParametersOffset] = safeOrigin.x;
      meshParameters[meshParametersOffset + 1u] = safeOrigin.y;
      meshParameters[meshParametersOffset + 2u] = safeOrigin.z;
      meshParameters[meshParametersOffset + 3u] = safeCellSize;
      meshParameters[meshParametersOffset + 4u] = select(getNaN(), isovalue, valid);
      meshParameters[meshParametersOffset + 5u] = 0.0;
    `
    })
  );
  return {voxel, mesh, valid};
}

function addSurfaceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  scenePlan: SplatMeasurementScenePlan,
  {grid, cellCount, triangleCapacity, maximumReachCells}: SplatMeasurementNodeProps,
  stageParameters: StageParameters,
  diagnostics: GraphDataView<'uint32'>
): MeasurementMesh {
  const scene = addSplatMeasurementPageNodes(graph, nodes, `${id}-pages`, scenePlan);
  const localization = addSceneLocalizationNodes(graph, nodes, id, scene, stageParameters.voxel);
  const density = createTransientView(graph, `${id}-density`, 'float32', cellCount);
  const voxelStatus = {
    invalidCount: createTransientView(graph, `${id}-voxel-invalid`, 'uint32', 1),
    candidateOverflow: createTransientView(graph, `${id}-voxel-overflow`, 'uint32', 1),
    unresolvedCount: createTransientView(graph, `${id}-voxel-unresolved`, 'uint32', 1),
    approximation: createTransientView(graph, `${id}-voxel-approximation`, 'uint32', 1)
  };
  const positions = createTransientView(
    graph,
    `${id}-triangles`,
    'float32x3',
    3 * triangleCapacity
  );
  const meshStatus = {
    count: createTransientView(graph, `${id}-mesh-count`, 'uint32', 1),
    requiredCount: createTransientView(graph, `${id}-mesh-required`, 'uint32', 1),
    overflow: createTransientView(graph, `${id}-mesh-overflow`, 'uint32', 1),
    complete: createTransientView(graph, `${id}-mesh-complete`, 'uint32', 1)
  };
  nodes.push(
    ...new GPUSplatToVoxelGrid({
      id: `${id}-voxel`,
      scene: localization ? {...scene, mask: localization.mask} : scene,
      grid,
      parameters: stageParameters.voxel,
      maximumReachCells,
      output: {density, status: voxelStatus}
    }).getCommandNodes(graph),
    ...new GPUSplatToMesh({
      id: `${id}-mesh`,
      field: density,
      grid,
      parameters: stageParameters.mesh,
      output: {positions, status: meshStatus}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-surface-diagnostics`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write'),
        getWGSLKernelBinding('invalidCount', voxelStatus.invalidCount),
        getWGSLKernelBinding('voxelOverflow', voxelStatus.candidateOverflow),
        getWGSLKernelBinding('unresolvedCount', voxelStatus.unresolvedCount),
        getWGSLKernelBinding('meshOverflow', meshStatus.overflow),
        getWGSLKernelBinding('meshComplete', meshStatus.complete),
        getWGSLKernelBinding('frameValidity', stageParameters.valid),
        ...(localization ? [getWGSLKernelBinding('localizationLoss', localization.count)] : [])
      ],
      body: /* wgsl */ `
        diagnostics[diagnosticsOffset + ${MEASUREMENT_INVALID_WORD}u] += invalidCount[invalidCountOffset];
        let reachOverflow = voxelOverflow[voxelOverflowOffset] & frameValidity[frameValidityOffset];
        diagnostics[diagnosticsOffset + ${MEASUREMENT_CANDIDATE_OVERFLOW_WORD}u] |=
          reachOverflow | meshOverflow[meshOverflowOffset];
        diagnostics[diagnosticsOffset + ${MEASUREMENT_UNRESOLVED_WORD}u] += unresolvedCount[unresolvedCountOffset];
        ${localization ? `diagnostics[diagnosticsOffset + ${MEASUREMENT_UNRESOLVED_WORD}u] += localizationLoss[localizationLossOffset];` : ''}
        diagnostics[diagnosticsOffset + ${MEASUREMENT_INCOMPLETE_WORD}u] |=
          select(1u, 0u, meshComplete[meshCompleteOffset] == 1u);
      `
    })
  );
  return {density, positions, count: meshStatus.count};
}

function addSceneLocalizationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  scene: GPUSplatScene,
  parameters: GraphDataView<'float32'>
) {
  const length = scene.positions.length;
  if (length === 0) return undefined;
  const mask = createTransientView(graph, `${id}-localization-mask`, 'uint32', length);
  const losses = createTransientView(graph, `${id}-localization-losses`, 'uint32', length);
  const count = createTransientView(graph, `${id}-localization-count`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-localize`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: length,
      bindings: [
        getWGSLKernelBinding('positions', scene.positions),
        getWGSLKernelBinding('scales', scene.scales),
        getWGSLKernelBinding('rotations', scene.rotations),
        getWGSLKernelBinding('opacities', scene.opacities),
        ...(scene.mask ? [getWGSLKernelBinding('inputMask', scene.mask)] : []),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('outputMask', mask, 'read_write'),
        getWGSLKernelBinding('losses', losses, 'read_write')
      ],
      declarations:
        SPLAT_COVARIANCE_WGSL +
        SCALED_QUOTIENT_WGSL +
        /* wgsl */ `
        fn measurementCanLocalize(displacement: f32, cellSize: f32) -> bool {
          if (displacement == 0.0) { return true; }
          if (frexp(displacement).exp - frexp(cellSize).exp > 128) { return false; }
          return isSplatFinite(getScaledQuotient(displacement, cellSize, 1.0, 0));
        }
      `,
      body: /* wgsl */ `
        let keep = ${scene.mask ? 'inputMask[inputMaskOffset + index]' : '1u'};
        outputMask[outputMaskOffset + index] = keep;
        losses[lossesOffset + index] = 0u;
        if (keep == 0u || parameters[parametersOffset + 4u] == 0.0) { return; }

        let positionBase = positionsOffset + 3u * index;
        let position = vec3f(positions[positionBase], positions[positionBase + 1u],
          positions[positionBase + 2u]);
        // With cellSize >= 2^-24 and |origin| <= 2^20, this interior quotient cannot overflow.
        if (all(abs(position) <= vec3f(0x1p100f))) { return; }
        let scaleBase = scalesOffset + 3u * index;
        let scale = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
        let rotationBase = rotationsOffset + 4u * index;
        let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
          rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
        if (!isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index])) { return; }

        let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
          parameters[parametersOffset + 2u]);
        let displacement = position - origin;
        let cellSize = parameters[parametersOffset + 3u];
        // Match the voxelizer's scaled quotient. A bounded origin keeps the subtraction finite.
        if (!measurementCanLocalize(displacement.x, cellSize) ||
            !measurementCanLocalize(displacement.y, cellSize) ||
            !measurementCanLocalize(displacement.z, cellSize)) {
          outputMask[outputMaskOffset + index] = 0u;
          losses[lossesOffset + index] = 1u;
        }
      `
    }),
    ...new GPUReduction({
      id: `${id}-sum-localization-losses`,
      input: losses,
      output: count,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  return {mask, count};
}

function addSurfaceAreaNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  surface: MeasurementMesh,
  surfaceArea: GraphDataView<'float32'>
): void {
  const area = createTransientView(
    graph,
    `${id}-triangle-area`,
    'float32',
    surface.positions.length / 3
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-face-area`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: area.length,
      bindings: [
        getWGSLKernelBinding('positions', surface.positions),
        getWGSLKernelBinding('count', surface.count),
        getWGSLKernelBinding('area', area, 'read_write')
      ],
      declarations: SPLAT_MEASUREMENT_GEOMETRY_WGSL + SPLAT_MEASUREMENT_READ_TRIANGLE_WGSL,
      body: /* wgsl */ `
        area[areaOffset + index] = 0.0;
        if (index >= count[countOffset]) { return; }
        let triangle = measurementReadTriangle(index);
        let firstEdge = triangle.second - triangle.first;
        let secondEdge = triangle.third - triangle.first;
        area[areaOffset + index] = 0.5 * measurementLength(cross(firstEdge, secondEdge));
      `
    }),
    ...new GPUReduction({
      id: `${id}-surface-area`,
      input: area,
      output: surfaceArea,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
}

function addHierarchyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  mesh: MeasurementMesh,
  leafCapacity: number
) {
  const triangleCapacity = mesh.positions.length / 3;
  const nodeCount = 2 * leafCapacity - 1;
  const minima = createTransientView(graph, `${id}-triangle-minima`, 'float32x3', triangleCapacity);
  const maxima = createTransientView(graph, `${id}-triangle-maxima`, 'float32x3', triangleCapacity);
  const nodeMinima = createTransientView(graph, `${id}-node-minima`, 'float32x3', nodeCount);
  const nodeMaxima = createTransientView(graph, `${id}-node-maxima`, 'float32x3', nodeCount);
  const nodeChildren = createTransientView(graph, `${id}-node-children`, 'uint32x2', nodeCount);
  const leafIds = createTransientView(graph, `${id}-leaf-ids`, 'uint32', leafCapacity);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-bounds`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: triangleCapacity,
      bindings: [
        getWGSLKernelBinding('positions', mesh.positions),
        getWGSLKernelBinding('count', mesh.count),
        getWGSLKernelBinding('minima', minima, 'read_write'),
        getWGSLKernelBinding('maxima', maxima, 'read_write')
      ],
      declarations: SPLAT_MEASUREMENT_GEOMETRY_WGSL + SPLAT_MEASUREMENT_READ_TRIANGLE_WGSL,
      body: /* wgsl */ `
      let lowerBase = minimaOffset + 3u * index;
      let upperBase = maximaOffset + 3u * index;
      // Empty source rows use a reversed bound. Their triangle tail is never read.
      var lower = vec3f(1.0);
      var upper = vec3f(0.0);
      if (index < count[countOffset]) {
        let triangle = measurementReadTriangle(index);
        lower = min(triangle.first, min(triangle.second, triangle.third));
        upper = max(triangle.first, max(triangle.second, triangle.third));
      }
      minima[lowerBase] = lower.x;
      minima[lowerBase + 1u] = lower.y;
      minima[lowerBase + 2u] = lower.z;
      maxima[upperBase] = upper.x;
      maxima[upperBase + 1u] = upper.y;
      maxima[upperBase + 2u] = upper.z;
    `
    })
  );

  // The fixed source view always fits leafCapacity. Per-frame padding is represented by empty
  // bounds, so the BVH's static source count/overflow do not describe the mesh's live prefix.
  nodes.push(
    ...new GPUBVH({
      id: `${id}-bvh`,
      minima,
      maxima,
      leafCapacity,
      nodeMinima,
      nodeMaxima,
      nodeChildren,
      leafIds,
      count: createTransientView(graph, `${id}-bvh-count`, 'uint32', 1),
      overflow: createTransientView(graph, `${id}-bvh-overflow`, 'uint32', 1)
    }).getCommandNodes(graph)
  );
  return {positions: mesh.positions, leafCapacity, nodeMinima, nodeMaxima, nodeChildren, leafIds};
}

function createStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  diagnostics: GraphDataView<'uint32'>,
  frameValidity: GraphDataView<'uint32'>,
  status: GPUSplatMeasurementStatus
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: SPLAT_MEASUREMENT_OPERATION,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('diagnostics', diagnostics),
      getWGSLKernelBinding('frameValidity', frameValidity),
      getWGSLKernelBinding('invalidOut', status.invalidCount, 'read_write'),
      getWGSLKernelBinding('overflowOut', status.candidateOverflow, 'read_write'),
      getWGSLKernelBinding('unresolvedOut', status.unresolvedCount, 'read_write'),
      getWGSLKernelBinding('approximationOut', status.approximation, 'read_write'),
      getWGSLKernelBinding('completeOut', status.complete, 'read_write'),
      ...(status.invalidParameters
        ? [getWGSLKernelBinding('invalidParametersOut', status.invalidParameters, 'read_write')]
        : [])
    ],
    body: /* wgsl */ `
      let candidateOverflow = diagnostics[diagnosticsOffset + ${MEASUREMENT_CANDIDATE_OVERFLOW_WORD}u];
      let unresolved = diagnostics[diagnosticsOffset + ${MEASUREMENT_UNRESOLVED_WORD}u];
      let incomplete = diagnostics[diagnosticsOffset + ${MEASUREMENT_INCOMPLETE_WORD}u];
      let invalidParameters = 1u - frameValidity[frameValidityOffset];
      invalidOut[invalidOutOffset] = diagnostics[diagnosticsOffset + ${MEASUREMENT_INVALID_WORD}u];
      overflowOut[overflowOutOffset] = candidateOverflow;
      unresolvedOut[unresolvedOutOffset] = unresolved;
      approximationOut[approximationOutOffset] = 1u;
      ${status.invalidParameters ? 'invalidParametersOut[invalidParametersOutOffset] = invalidParameters;' : ''}
      completeOut[completeOutOffset] = select(0u, 1u,
        (candidateOverflow | unresolved | incomplete | invalidParameters) == 0u);
    `
  });
}
