// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {createLoadBalancedForEachNode} from '../../analysis-core/kernels/load-balanced-for-each';
import {createSaturatedCountScanNodes} from '../../analysis-core/kernels/scan-total';
import {VOXEL_PLANE_ARITHMETIC_WGSL} from '../../analysis-core/kernels/voxel-plane-arithmetic-wgsl';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUVolumeVoxelizationOutput,
  GPUVolumeVoxelizationTriangleMesh
} from './gpu-volume-voxelization';
import type {GPUVolumeVoxelizationGrid} from './voxelization-parameters';
import {
  createVolumeBinaryDensityNode,
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL,
  VOLUME_MARK_OCCUPANCY_WGSL,
  VOLUME_VOXELIZATION_OPERATION,
  type VolumeDiagnostics
} from './voxelization-kernels';
import {
  getVolumeTriangleInputWGSL,
  TRIANGLE_LOAD_WGSL,
  TRIANGLE_PLANE_PREDICATES_WGSL,
  TRIANGLE_PARITY_WGSL,
  TRIANGLE_SURFACE_BOUNDS_WGSL,
  TRIANGLE_SURFACE_WGSL
} from './voxelization-mesh-wgsl';
import {VOXEL_GRID_COMPARISON_WGSL} from './voxelization-predicates-wgsl';

export function getVolumeTriangleCount(input: GPUVolumeVoxelizationTriangleMesh): number {
  return input.indices?.length ?? input.positions.length / 3;
}

export function createVolumeMeshNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPUVolumeVoxelizationGrid,
  input: GPUVolumeVoxelizationTriangleMesh,
  output: GPUVolumeVoxelizationOutput,
  diagnostics: VolumeDiagnostics
): GPUCommandNode<Parameters>[] {
  const cellCount = output.density.length;
  const triangleCount = getVolumeTriangleCount(input);
  if (triangleCount === 0 || input.mode === 'surface') {
    const clear = createFillNode(graph, {
      id: `${id}-clear-occupancy`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      view: output.occupancy,
      type: 'u32',
      value: '0u'
    });
    const density = createVolumeBinaryDensityNode(graph, id, diagnostics, cellCount, output);
    if (triangleCount === 0) return [clear, density];
    return [
      clear,
      ...createTriangleCandidateNodes(graph, id, grid, input, diagnostics, output.occupancy),
      density
    ];
  }

  const events = createTransientView(graph, `${id}-parity-events`, 'uint32', cellCount);
  const prefix = createTransientView(graph, `${id}-parity-prefix`, 'uint32', cellCount);
  return [
    createFillNode(graph, {
      id: `${id}-clear-parity-events`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      view: events,
      type: 'u32',
      value: '0u'
    }),
    ...createTriangleCandidateNodes(graph, id, grid, input, diagnostics, events),
    ...new GPUScan({
      id: `${id}-scan-parity`,
      input: events,
      output: prefix,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-solid`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'publish-solid',
      bindings: [
        getWGSLKernelBinding('prefix', prefix),
        getWGSLKernelBinding('occupancy', output.occupancy, 'read_write'),
        getWGSLKernelBinding('density', output.density, 'read_write')
      ],
      invocationCount: output.occupancy.length,
      declarations: VOLUME_DIMENSIONS_WGSL,
      constants: getVolumeDimensions(grid),
      body: `let columns = WIDTH * HEIGHT;
  let cellCount = columns * DEPTH;
  var bits = 0u;
  for (var bit = 0u; bit < 32u; bit++) {
    let voxel = index * 32u + bit;
    if (voxel < cellCount) {
      let columnBase = (voxel % columns) * DEPTH;
      let reverseLayer = DEPTH - 1u - voxel / columns;
      let columnParity = prefix[prefixOffset + columnBase + reverseLayer];
      var earlierColumns = 0u;
      if (columnBase != 0u) { earlierColumns = prefix[prefixOffset + columnBase - 1u]; }
      let filled = (columnParity ^ earlierColumns) & 1u;
      density[densityOffset + voxel] = filled;
      bits |= filled << bit;
    }
  }
  occupancy[occupancyOffset + index] = bits;`
    })
  ];
}

function createTriangleCandidateNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPUVolumeVoxelizationGrid,
  input: GPUVolumeVoxelizationTriangleMesh,
  diagnostics: VolumeDiagnostics,
  destination: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const triangleCount = getVolumeTriangleCount(input);
  const solid = input.mode === 'solid';
  const boxes = createTransientView(graph, `${id}-triangle-boxes`, 'uint32x3', triangleCount * 2);
  const triangles = createTransientView(graph, `${id}-triangles`, 'float32x3', triangleCount * 3);
  const counts = createTransientView(graph, `${id}-triangle-counts`, 'uint32', triangleCount);
  const offsets = createTransientView(graph, `${id}-triangle-offsets`, 'uint32', triangleCount + 1);
  const total = createTransientView(graph, `${id}-candidate-total`, 'uint32', 1);
  const triangleBindings = [
    getWGSLKernelBinding('positions', input.positions),
    ...(input.indices ? [getWGSLKernelBinding('indices', input.indices)] : []),
    getWGSLKernelBinding('parameters', grid.parameters)
  ];
  const dimensionConstants = getVolumeDimensions(grid);
  const triangleInput = getVolumeTriangleInputWGSL(input.indices !== undefined, solid);
  // The shared visitor owns its pipeline overrides. Grid dimensions are fixed topology here.
  const visitDimensions = VOLUME_DIMENSIONS_WGSL.replace(
    /override (WIDTH|HEIGHT|DEPTH): u32;/g,
    (_, dimension: keyof typeof dimensionConstants) =>
      `const ${dimension}: u32 = ${dimensionConstants[dimension]}u;`
  );
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-triangle-boxes`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: solid ? 'triangle-column-bounds' : 'triangle-voxel-bounds',
      bindings: [
        ...triangleBindings,
        getWGSLKernelBinding('diagnostics', diagnostics, 'atomic'),
        getWGSLKernelBinding('boxes', boxes, 'read_write'),
        getWGSLKernelBinding('counts', counts, 'read_write'),
        getWGSLKernelBinding('triangles', triangles, 'read_write')
      ],
      invocationCount: triangleCount,
      declarations: `${VOLUME_DIMENSIONS_WGSL}
${triangleInput}
${TRIANGLE_PLANE_PREDICATES_WGSL}
${solid ? '' : TRIANGLE_SURFACE_BOUNDS_WGSL}`,
      constants: {...dimensionConstants, POSITION_COUNT: input.positions.length},
      body: `counts[countsOffset + index] = 0u;
  if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  let rows = getTriangleRows(index);
  if (any(rows >= vec3u(POSITION_COUNT))) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  let firstVertex = loadMeshVertex(rows.x);
  let secondVertex = loadMeshVertex(rows.y);
  let thirdVertex = loadMeshVertex(rows.z);
  if (!firstVertex.valid || !secondVertex.valid || !thirdVertex.valid) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  let triangle = Triangle(firstVertex.coordinates, secondVertex.coordinates, thirdVertex.coordinates);
  let normalSigns = ${solid ? 'getTriangleNormalSigns(triangle)' : 'getSurfaceNormalSigns(triangle, isUnitGrid(getOrigin(), getVoxelSize()))'};
  if (all(normalSigns == vec3i(0))) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  ${
    solid
      ? `if (normalSigns.z == 0) { return; }
  // Include the XY centers on the bounding box. Keep crossings at any Z.
  let minimum = min(triangle.first.xy, min(triangle.second.xy, triangle.third.xy));
  let maximum = max(triangle.first.xy, max(triangle.second.xy, triangle.third.xy));
  let first = vec2i(ceil(minimum - vec2f(0.5)));
  let last = vec2i(floor(maximum - vec2f(0.5)));
  let begin = vec3i(max(first, vec2i(0)), 0);
  let end = vec3i(min(last, vec2i(i32(WIDTH), i32(HEIGHT)) - vec2i(1)), 0);`
      : `let origin = getOrigin();
  let size = getVoxelSize();
  let x = getSurfaceAxisBounds(vec3f(triangle.first.x, triangle.second.x, triangle.third.x), origin.x, size, WIDTH);
  let y = getSurfaceAxisBounds(vec3f(triangle.first.y, triangle.second.y, triangle.third.y), origin.y, size, HEIGHT);
  let z = getSurfaceAxisBounds(vec3f(triangle.first.z, triangle.second.z, triangle.third.z), origin.z, size, DEPTH);
  let begin = vec3i(x.x, y.x, z.x);
  let end = vec3i(x.y, y.y, z.y);`
  }
  if (any(begin > end)) { return; }
  let span = vec3u(end - begin + vec3i(1));
  let firstWord = boxesOffset + index * 6u;
  boxes[firstWord] = u32(begin.x);
  boxes[firstWord + 1u] = u32(begin.y);
  boxes[firstWord + 2u] = u32(begin.z);
  boxes[firstWord + 3u] = span.x;
  boxes[firstWord + 4u] = span.y;
  let normalCodes = vec3u(normalSigns + vec3i(1));
  boxes[firstWord + 5u] = normalCodes.x | (normalCodes.y << 2u) | (normalCodes.z << 4u);
  storeMeshVertex(index * 3u, triangle.first);
  storeMeshVertex(index * 3u + 1u, triangle.second);
  storeMeshVertex(index * 3u + 2u, triangle.third);
  counts[countsOffset + index] = span.x * span.y * span.z;`
    }),
    ...createSaturatedCountScanNodes(graph, {
      id: `${id}-candidate-scan`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      counts,
      offsets,
      total,
      rowCount: triangleCount
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-close-offsets`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'close-candidate-offsets',
      bindings: [
        getWGSLKernelBinding('offsets', offsets, 'read_write'),
        getWGSLKernelBinding('total', total),
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write')
      ],
      invocationCount: 1,
      declarations: 'override TRIANGLE_COUNT: u32;\noverride CANDIDATE_CAPACITY: u32;',
      constants: {TRIANGLE_COUNT: triangleCount, CANDIDATE_CAPACITY: input.candidateCapacity},
      body: `let count = total[totalOffset];
  let overflow = count > CANDIDATE_CAPACITY;
  diagnostics[diagnosticsOffset + 1u] = select(0u, 1u, overflow);
  // The CSR visitor clamps every row end to this terminal word, so overflow visits no items.
  offsets[offsetsOffset + TRIANGLE_COUNT] = select(count, 0u, overflow);`
    }),
    createLoadBalancedForEachNode(graph, {
      id: `${id}-visit-candidates`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: solid ? 'triangle-ray-parity' : 'triangle-box-sat',
      offsets,
      itemCapacity: input.candidateCapacity,
      bindings: [
        getWGSLKernelBinding('triangles', triangles),
        getWGSLKernelBinding('boxes', boxes),
        ...(solid ? [] : [getWGSLKernelBinding('parameters', grid.parameters)]),
        getWGSLKernelBinding(solid ? 'events' : 'occupancy', destination, 'atomic')
      ],
      declarations: `${visitDimensions}
${solid ? VOXEL_PLANE_ARITHMETIC_WGSL : `${VOLUME_GRID_WGSL}\n${VOXEL_GRID_COMPARISON_WGSL}\n${TRIANGLE_SURFACE_BOUNDS_WGSL}`}
${TRIANGLE_PLANE_PREDICATES_WGSL}
${TRIANGLE_LOAD_WGSL}
${solid ? TRIANGLE_PARITY_WGSL : `${TRIANGLE_SURFACE_WGSL}\n${VOLUME_MARK_OCCUPANCY_WGSL}`}
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  let firstWord = boxesOffset + row * 6u;
  let begin = vec3u(boxes[firstWord], boxes[firstWord + 1u], boxes[firstWord + 2u]);
  let spanX = boxes[firstWord + 3u];
  let spanY = boxes[firstWord + 4u];
  let localItem = item - loadBalancedOffsets[loadBalancedOffsetsOffset + row];
  let localItemRow = localItem / spanX;
  let cell = begin + vec3u(localItem % spanX, localItemRow % spanY, localItemRow / spanY);
  let signsWord = boxes[firstWord + 5u];
  let normalSigns = vec3i(vec3u(signsWord, signsWord >> 2u, signsWord >> 4u) & vec3u(3u)) - vec3i(1);
  let triangle = loadMeshTriangle(row);
  ${
    solid
      ? `let crossedLayers = getCrossedLayerCount(triangle, normalSigns.z, vec2f(cell.xy) + vec2f(0.5));
  if (crossedLayers != 0u) {
    // Column-major, descending Z: toggle before the highest center strictly below the crossing.
    let eventIndex = (cell.x + WIDTH * cell.y) * DEPTH + DEPTH - crossedLayers;
    atomicXor(&events[eventsOffset + eventIndex], 1u);
  }`
      : `if (triangleOverlapsVoxel(triangle, normalSigns, cell, getOrigin(), getVoxelSize())) { markOccupied(getVolumeIndex(cell)); }`
  }
}`
    })
  ];
}
